import json

from triage.agent import Config, investigate
from triage.llm import ScriptedLLM
from triage.records import Citation, Claim
from triage.retriever import HashEmbedder, Retriever, chunk_file, RUNBOOK_DIR
from triage.tools import Toolbox
from triage.verify import verify_claims


def make(tmp_path):
    return Retriever(HashEmbedder(), cache_path=tmp_path / "cache.json")


def test_chunks_keep_verbatim_text_and_line_numbers():
    ch = chunk_file(RUNBOOK_DIR / "cuda_oom.md")
    lines = (RUNBOOK_DIR / "cuda_oom.md").read_text(encoding="utf-8").splitlines()
    assert len(ch) >= 3
    for c in ch:
        assert c.text.splitlines() == lines[c.start - 1:c.end]


def test_search_finds_the_right_runbook(tmp_path):
    r = make(tmp_path)
    assert "cuda_oom.md" in r.search("job died with CUDA out of memory").split("\n== ")[1]
    assert "gpu_xid.md" in r.search("NVRM Xid 79 GPU has fallen off the bus").split("\n== ")[1]
    assert "nccl_timeout.md" in r.search("NCCL allreduce collective timeout").split("\n== ")[1]


def test_vectors_are_cached_on_disk(tmp_path):
    class Counting(HashEmbedder):
        calls = 0
        def embed(self, texts, kind):
            if kind == "passage":
                Counting.calls += 1
            return super().embed(texts, kind)
    Retriever(Counting(), cache_path=tmp_path / "c.json").search("out of memory")
    first = Counting.calls
    Retriever(Counting(), cache_path=tmp_path / "c.json").search("out of memory")
    assert first == 1 and Counting.calls == 1  # second instance reused the cache


def test_falls_back_to_keywords_and_says_so(tmp_path):
    class Broken(HashEmbedder):
        def embed(self, texts, kind):
            raise ConnectionError("down")
    out = Retriever(Broken(), cache_path=tmp_path / "c.json").search("out of memory")
    assert "keyword fallback" in out and "cuda_oom.md" in out


def test_runbook_quotes_verify_like_any_tool_output(tmp_path):
    (tmp_path / "job.json").write_text("{}")
    tb = Toolbox(tmp_path, make(tmp_path))
    tc = tb.call("runbook_search", {"query": "CUDA out of memory"})
    quote = "Peak memory grows with batch size."
    assert quote in " ".join(tc.output.split())  # it really came back from the tool
    fake = "Peak memory shrinks with batch size."
    assert verify_claims([Claim("x", [Citation(tc.call_id, fake)])], tb.calls) == 0.0
    claims = [Claim("runbook says to lower batch size", [Citation(tc.call_id, quote)])]
    assert verify_claims(claims, tb.calls) == 1.0


def test_tool_hidden_without_retriever(tmp_path):
    tb = Toolbox(tmp_path)
    assert "runbook_search" not in tb.spec()
    assert tb.call("runbook_search", {"query": "x"}).output.startswith("ERROR: unknown tool")


def test_agent_can_use_runbook_search(tmp_path):
    (tmp_path / "job.json").write_text(json.dumps({"batch_size": 64, "mem_limit_mb": 1000, "base_mb": 200, "per_sample_mb": 20}))
    (tmp_path / "train.log").write_text("RuntimeError: CUDA out of memory\n")
    llm = ScriptedLLM([json.dumps({"tool": "runbook_search", "args": {"query": "CUDA out of memory"}}),
                       json.dumps({"final": {"abstain": True}})])
    inc = investigate({}, tmp_path, llm, Config(), make(tmp_path))
    assert inc.tool_calls[0].name == "runbook_search" and "cuda_oom.md" in inc.tool_calls[0].output
    assert "runbook_search" in llm.seen[0][0]["content"]
