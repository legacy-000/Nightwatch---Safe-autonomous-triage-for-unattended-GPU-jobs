<#
.SYNOPSIS
  Start and stop a temporary GPU model endpoint on YOUR AWS account for the Nightwatch live demo.

.DESCRIPTION
  Creates ONE g5.xlarge GPU instance running an open model (default Qwen2.5-7B-Instruct) behind an
  OpenAI-compatible endpoint (vLLM), plus one security group. Paste the printed URL / model / key into the
  web app's "My endpoint" tab (python -m triage.webapp).

  Safety properties (all checked in the code below, none are promises about AWS):
    * Nothing is created unless you run "up" and type  launch  (or pass -Yes). "plan" is fully offline.
    * No IAM users, no access keys, no key pair, no SSH. It uses whatever AWS CLI login you already have.
    * The endpoint port is open ONLY to one IP address (yours), and needs a random one-time API key.
    * The instance TERMINATES ITSELF after -Hours (default 3, max 8), even if you forget "down".
    * Every resource is tagged Project=nightwatch-demo; "down" removes them and then lists what is left.
  Known limits:
    * The endpoint is plain http. The key and the logs cross the internet unencrypted between you and the VM.
      It is a throw-away key on a throw-away machine, but do not paste anything sensitive into the app while it is up.
    * Cold start takes about 10-20 minutes (boot, pull the vLLM image, download the model, load it).
      START IT BEFORE THE INTERVIEW. "up -Wait" blocks until the endpoint answers.
    * New AWS accounts often have a quota of 0 for G-type GPU instances. "check" tells you; a quota increase can
      take hours to days, so do this well ahead of time.
    * The agent was only measured with the NVIDIA Nemotron model. A different model may behave differently.
    * Costs money: g5.xlarge is roughly 1 USD/hour on-demand in us-east-1 (verify current pricing) plus a few cents of disk.
    * This script has not been run against a real account by its author; run "check" and "plan" first.

.EXAMPLE
  .\nightwatch_aws.ps1 plan                 # offline: shows what would be created and the cost
  .\nightwatch_aws.ps1 check                # read-only AWS calls: login, quota, default VPC, image
  .\nightwatch_aws.ps1 up -Wait             # creates it (asks you to type "launch"), waits until it answers
  .\nightwatch_aws.ps1 status               # is it ready? prints the URL / model / key again
  .\nightwatch_aws.ps1 allow-me             # your IP changed (new network)? re-open the port for your current IP
  .\nightwatch_aws.ps1 down                 # delete everything it created, then list what is left
#>
[CmdletBinding()]
param(
  [Parameter(Position = 0)][ValidateSet('plan', 'check', 'up', 'status', 'allow-me', 'down')][string]$Mode = 'plan',
  [string]$Region = 'us-east-1',
  [string]$Model = 'Qwen/Qwen2.5-7B-Instruct',
  [string]$InstanceType = 'g5.xlarge',
  [ValidateRange(1, 8)][int]$Hours = 3,
  [ValidateRange(60, 500)][int]$DiskGb = 120,
  [string]$AllowCidr,
  [switch]$Wait,
  [switch]$Yes,
  [switch]$CopyKey
)
$ErrorActionPreference = 'Stop'
$Tag = 'nightwatch-demo'
$StatePath = Join-Path $PSScriptRoot '.nightwatch_aws_state.json'
$AmiParam = '/aws/service/deeplearning/ami/x86_64/base-oss-nvidia-driver-gpu-ubuntu-22.04/latest/ami-id'
$Port = 8000
$VcpusNeeded = @{ 'g5.xlarge' = 4; 'g5.2xlarge' = 8; 'g6.xlarge' = 4; 'g4dn.xlarge' = 4 }
$ApproxUsdPerHour = @{ 'g5.xlarge' = 1.01; 'g5.2xlarge' = 1.21; 'g6.xlarge' = 0.80; 'g4dn.xlarge' = 0.53 }

function Say($m) { Write-Host $m }
function Aws {
  # Runs the AWS CLI; returns its text output; throws on failure. Arguments never contain the API key.
  # Call the AWS CLI program explicitly: a bare `aws` here would resolve to this function and recurse forever.
  $exe = (Get-Command aws -CommandType Application -ErrorAction Stop | Select-Object -First 1).Source
  # Windows PowerShell 5.1 turns every stderr line of a native program into an ErrorRecord, which is fatal under
  # ErrorActionPreference=Stop. Relax it for this call only, and turn the records back into plain text.
  $old = $ErrorActionPreference; $ErrorActionPreference = 'Continue'
  try { $out = & $exe @args 2>&1 | ForEach-Object { "$_" } | Where-Object { $_ -ne "System.Management.Automation.RemoteException" } } finally { $ErrorActionPreference = $old }
  if ($LASTEXITCODE -ne 0) { throw "aws $($args[0..([Math]::Min(2, $args.Count - 1))] -join ' ') failed: $($out -join ' ')" }
  ($out | Out-String).Trim()
}
function AwsJson { $t = Aws @args; if ($t) { $t | ConvertFrom-Json } }
function Need-Aws {
  if (-not (Get-Command aws -CommandType Application -ErrorAction SilentlyContinue)) { throw 'The AWS CLI is not installed or not on PATH.' }
}
function Write-LF([string]$path, [string]$text) {
  [IO.File]::WriteAllText($path, $text.Replace("`r`n", "`n"), (New-Object Text.UTF8Encoding $false))
}
function Load-State { if (Test-Path $StatePath) { Get-Content $StatePath -Raw | ConvertFrom-Json } else { $null } }
function Save-State($o) { $o | ConvertTo-Json | Set-Content -Path $StatePath -Encoding UTF8 }
function My-Cidr {
  if ($AllowCidr) { return $AllowCidr }
  $ip = (Invoke-RestMethod -Uri 'https://checkip.amazonaws.com' -TimeoutSec 15).ToString().Trim()
  if ($ip -notmatch '^\d{1,3}(\.\d{1,3}){3}$') { throw "could not determine your public IP (got '$ip'); pass -AllowCidr x.x.x.x/32" }
  "$ip/32"
}
function New-ApiKey {
  $b = New-Object byte[] 24
  [Security.Cryptography.RandomNumberGenerator]::Create().GetBytes($b)
  'nw-' + (($b | ForEach-Object { $_.ToString('x2') }) -join '')
}
function Show-Plan {
  $usd = $ApproxUsdPerHour[$InstanceType]; if (-not $usd) { $usd = 1.5 }
  Say ''
  Say ("This will create, in your AWS account, in region {0}:" -f $Region)
  Say "  1 x EC2 instance        $InstanceType (GPU), Ubuntu 22.04 Deep Learning Base AMI, $DiskGb GB gp3 disk, IMDSv2 required"
  Say "  1 x security group      inbound TCP $Port from ONE address only (your public IP), nothing else; no SSH"
  Say "  runs                    vLLM serving $Model on port $Port, protected by a random one-time API key"
  Say "  tags                    Project=$Tag, Owner=nightwatch-demo on everything"
  Say ''
  Say "  It terminates itself after $Hours hour(s) even if you forget 'down'."
  Say ("  Approximate cost         ~{0:N2} USD/hour while running, about {1:N2} USD at the {2}-hour cap (check current pricing)" -f $usd, ($usd * $Hours), $Hours)
  Say '  It will NOT create: IAM users or roles, access keys, key pairs, load balancers, NAT gateways, elastic IPs.'
  Say ''
}
function Ready([object]$s) {
  try {
    $h = @{ Authorization = "Bearer $($s.api_key)" }
    $r = Invoke-RestMethod -Uri "http://$($s.ip):$Port/v1/models" -Headers $h -TimeoutSec 10
    return [bool]($r.data | Where-Object { $_.id -eq $s.model })
  } catch { return $false }
}
function Print-Connection([object]$s) {
  Say ''
  Say 'Paste these into the web app (python -m triage.webapp), "My endpoint" tab:'
  Say "  Base URL : http://$($s.ip):$Port/v1"
  Say "  Model id : $($s.model)"
  if ($CopyKey) { Set-Clipboard -Value $s.api_key; Say '  API key  : copied to your clipboard' } else { Say "  API key  : $($s.api_key)" }
  Say "  Stops by : $($s.expires)  (it terminates itself then)"
  Say ''
}
function Describe-Instance([string]$id) {
  $d = AwsJson ec2 describe-instances --region $Region --instance-ids $id
  $d.Reservations[0].Instances[0]
}

# ------------------------------------------------------------------ modes
if ($Mode -eq 'plan') { Show-Plan; Say 'Nothing was created and AWS was not contacted. Next: "check", then "up -Wait".'; return }

Need-Aws

if ($Mode -eq 'check') {
  Say 'Read-only checks (nothing is created):'
  $id = AwsJson sts get-caller-identity
  Say "  logged in as account $($id.Account) ($($id.Arn -replace '^arn:aws:','arn:..:'))"
  try {
    $q = AwsJson service-quotas get-service-quota --service-code ec2 --quota-code L-DB2E81BA --region $Region
    $need = $VcpusNeeded[$InstanceType]; if (-not $need) { $need = 8 }
    if ([double]$q.Quota.Value -ge $need) { Say "  GPU quota in ${Region}: $($q.Quota.Value) vCPUs (need $need) OK" }
    else { Say "  GPU quota in ${Region}: $($q.Quota.Value) vCPUs but $need are needed. REQUEST AN INCREASE for 'Running On-Demand G and VT instances' (Service Quotas console) and wait for approval before the interview." }
  } catch { Say "  could not read the quota ($($_.Exception.Message)); 'up' will tell you if the launch is refused" }
  $vpc = AwsJson ec2 describe-vpcs --region $Region --filters 'Name=isDefault,Values=true'
  if ($vpc.Vpcs.Count -ge 1) { Say "  default VPC: $($vpc.Vpcs[0].VpcId) OK" } else { Say '  NO default VPC in this region: this script cannot launch here (pick another -Region).' }
  try { $ami = Aws ssm get-parameter --region $Region --name $AmiParam --query Parameter.Value --output text; Say "  GPU base image: $ami OK" }
  catch { Say "  could not resolve the image parameter: $($_.Exception.Message)" }
  $ex = AwsJson ec2 describe-instances --region $Region --filters "Name=tag:Project,Values=$Tag" 'Name=instance-state-name,Values=pending,running,stopping,stopped'
  $n = @($ex.Reservations | ForEach-Object { $_.Instances }).Count
  if ($n) { Say "  NOTE: $n instance(s) from an earlier run still exist. Run 'down' first." } else { Say '  no earlier nightwatch-demo instances: clean.' }
  return
}

if ($Mode -eq 'status') {
  $s = Load-State; if (-not $s) { throw "no state file ($StatePath): nothing launched from this folder. Use 'down' to look for strays." }
  $i = Describe-Instance $s.instance_id
  Say "instance $($s.instance_id): $($i.State.Name)"
  if ($i.State.Name -ne 'running') { Say "It is not running (it may have reached its time limit). Run 'down' to clean up the rest."; return }
  if ($i.PublicIpAddress -and $i.PublicIpAddress -ne $s.ip) { $s.ip = $i.PublicIpAddress; Save-State $s }
  if (Ready $s) { Say 'READY: the endpoint answers.'; Print-Connection $s }
  else {
    Say 'Not answering yet (cold start takes about 10-20 minutes). Last boot messages:'
    try { (Aws ec2 get-console-output --region $Region --instance-id $s.instance_id --latest --output text) -split "`n" | Where-Object { $_ -match 'nightwatch' } | Select-Object -Last 6 | ForEach-Object { Say "  $_" } } catch { Say '  (no console output yet)' }
  }
  return
}

if ($Mode -eq 'allow-me') {
  $s = Load-State; if (-not $s) { throw 'no state file: nothing to update.' }
  $new = My-Cidr
  if ($s.cidr -and $s.cidr -ne $new) {
    Aws ec2 revoke-security-group-ingress --region $Region --group-id $s.sg_id --protocol tcp --port $Port --cidr $s.cidr | Out-Null
  }
  if ($s.cidr -ne $new) { Aws ec2 authorize-security-group-ingress --region $Region --group-id $s.sg_id --protocol tcp --port $Port --cidr $new | Out-Null }
  $s.cidr = $new; Save-State $s
  Say "Port $Port is now open only to $new."; return
}

function Down {
  # Finds everything tagged Project=nightwatch-demo in the region (not only what the state file knows) and removes it.
  $ins = AwsJson ec2 describe-instances --region $Region --filters "Name=tag:Project,Values=$Tag" 'Name=instance-state-name,Values=pending,running,stopping,stopped'
  $ids = @($ins.Reservations | ForEach-Object { $_.Instances } | ForEach-Object { $_.InstanceId })
  if ($ids.Count) {
    Say "terminating: $($ids -join ', ')"
    Aws ec2 terminate-instances --region $Region --instance-ids @ids | Out-Null
    Aws ec2 wait instance-terminated --region $Region --instance-ids @ids | Out-Null
  }
  $sgs = AwsJson ec2 describe-security-groups --region $Region --filters "Name=tag:Project,Values=$Tag"
  foreach ($g in @($sgs.SecurityGroups)) {
    for ($t = 0; $t -lt 12; $t++) {
      try { Aws ec2 delete-security-group --region $Region --group-id $g.GroupId | Out-Null; Say "deleted security group $($g.GroupId)"; break }
      catch { if ($t -eq 11) { Say "could not delete $($g.GroupId) yet (still in use): run 'down' again in a minute" } else { Start-Sleep -Seconds 10 } }
    }
  }
  if (Test-Path $StatePath) { Remove-Item $StatePath -Force }
  $left = AwsJson ec2 describe-instances --region $Region --filters "Name=tag:Project,Values=$Tag" 'Name=instance-state-name,Values=pending,running,stopping,stopped'
  $lg = AwsJson ec2 describe-security-groups --region $Region --filters "Name=tag:Project,Values=$Tag"
  $a = @($left.Reservations | ForEach-Object { $_.Instances }).Count; $b = @($lg.SecurityGroups).Count
  if ($a -eq 0 -and $b -eq 0) { Say "Clean: no instances or security groups tagged Project=$Tag remain in $Region. Nothing is billing." }
  else { Say "STILL PRESENT in ${Region}: $a instance(s), $b security group(s). Run 'down' again, or check the EC2 console." }
}

if ($Mode -eq 'down') { Down; return }

# ------------------------------------------------------------------ up
if (Load-State) { throw "a launch from this folder already exists ($StatePath). Run 'status', or 'down' first." }
$id = AwsJson sts get-caller-identity
Say "AWS account $($id.Account), region $Region"
Show-Plan
if (-not $Yes) { if ((Read-Host 'Type  launch  to create these resources (anything else cancels)') -ne 'launch') { Say 'Cancelled. Nothing was created.'; return } }

$need = $VcpusNeeded[$InstanceType]; if (-not $need) { $need = 8 }
try {
  $q = AwsJson service-quotas get-service-quota --service-code ec2 --quota-code L-DB2E81BA --region $Region
  if ([double]$q.Quota.Value -lt $need) { throw "Your GPU quota in $Region is $($q.Quota.Value) vCPUs but $need are needed. Request an increase for 'Running On-Demand G and VT instances' in Service Quotas, wait for approval, then retry. Nothing was created." }
} catch { if ($_.Exception.Message -like 'Your GPU quota*') { throw }; Say "  (could not read the quota: $($_.Exception.Message); continuing)" }

$vpc = AwsJson ec2 describe-vpcs --region $Region --filters 'Name=isDefault,Values=true'
if ($vpc.Vpcs.Count -lt 1) { throw "no default VPC in $Region; pick another -Region. Nothing was created." }
$ami = Aws ssm get-parameter --region $Region --name $AmiParam --query Parameter.Value --output text
$cidr = My-Cidr
$key = New-ApiKey
$expires = (Get-Date).AddHours($Hours).ToString('yyyy-MM-dd HH:mm')
$tmp = Join-Path ([IO.Path]::GetTempPath()) ("nightwatch_" + [guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $tmp | Out-Null
$state = [ordered]@{ region = $Region; model = $Model; cidr = $cidr; api_key = $key; expires = $expires; sg_id = $null; instance_id = $null; ip = $null }
try {
  $sg = Aws ec2 create-security-group --region $Region --group-name ("nightwatch-demo-" + (Get-Random -Maximum 99999)) --description 'Nightwatch demo model endpoint (temporary)' --vpc-id $vpc.Vpcs[0].VpcId --tag-specifications "ResourceType=security-group,Tags=[{Key=Project,Value=$Tag},{Key=Owner,Value=nightwatch-demo}]" --query GroupId --output text
  $state.sg_id = $sg; Save-State $state   # saved immediately so 'down' can always clean up
  Aws ec2 authorize-security-group-ingress --region $Region --group-id $sg --protocol tcp --port $Port --cidr $cidr | Out-Null

  $mins = $Hours * 60
  $userData = @"
#!/bin/bash
exec > >(tee /var/log/nightwatch-boot.log | logger -t nightwatch -s 2>/dev/console) 2>&1
echo "nightwatch: boot script started"
shutdown -h +$mins "nightwatch demo time limit"
for i in `$(seq 1 60); do docker info >/dev/null 2>&1 && break; sleep 5; done
echo "nightwatch: docker ready, pulling vLLM and loading $Model (this takes several minutes)"
docker run -d --name vllm --restart unless-stopped --gpus all --ipc=host -p ${Port}:8000 \
  -e VLLM_API_KEY=$key -v /opt/hf:/root/.cache/huggingface \
  vllm/vllm-openai:latest --model $Model --served-model-name $Model --max-model-len 16384 --gpu-memory-utilization 0.90
echo "nightwatch: container started, waiting for the model to load"
"@
  Write-LF (Join-Path $tmp 'userdata.sh') $userData
  Write-LF (Join-Path $tmp 'bdm.json') ('[{"DeviceName":"/dev/sda1","Ebs":{"VolumeSize":' + $DiskGb + ',"VolumeType":"gp3","DeleteOnTermination":true}}]')
  Write-LF (Join-Path $tmp 'tags.json') ('[{"ResourceType":"instance","Tags":[{"Key":"Name","Value":"nightwatch-demo-model"},{"Key":"Project","Value":"' + $Tag + '"},{"Key":"Owner","Value":"nightwatch-demo"}]},{"ResourceType":"volume","Tags":[{"Key":"Project","Value":"' + $Tag + '"},{"Key":"Owner","Value":"nightwatch-demo"}]}]')

  $inst = Aws ec2 run-instances --region $Region --image-id $ami --instance-type $InstanceType --count 1 `
    --security-group-ids $sg --associate-public-ip-address --instance-initiated-shutdown-behavior terminate `
    --metadata-options 'HttpTokens=required,HttpEndpoint=enabled' `
    --block-device-mappings "file://$($tmp -replace '\\','/')/bdm.json" `
    --tag-specifications "file://$($tmp -replace '\\','/')/tags.json" `
    --user-data "file://$($tmp -replace '\\','/')/userdata.sh" --query 'Instances[0].InstanceId' --output text
  $state.instance_id = $inst; Save-State $state
  Say "instance $inst launched; waiting for it to be running..."
  Aws ec2 wait instance-running --region $Region --instance-ids $inst | Out-Null
  $state.ip = (Describe-Instance $inst).PublicIpAddress; Save-State $state
}
catch {
  Say "Launch failed: $($_.Exception.Message)"
  Say 'Cleaning up whatever was created...'
  try { Down } catch { Say "cleanup also failed ($($_.Exception.Message)); run '.\nightwatch_aws.ps1 down'" }
  throw
}
finally { Remove-Item $tmp -Recurse -Force -ErrorAction SilentlyContinue }   # the temp folder held the key inside userdata.sh

Say 'The machine is running. The model still has to download and load (about 10-20 minutes).'
Print-Connection ([pscustomobject]$state)
Say "Check progress with:  .\nightwatch_aws.ps1 status      Remove everything with:  .\nightwatch_aws.ps1 down"
if ($Wait) {
  Say 'Waiting for the endpoint to answer (up to 35 minutes)...'
  $deadline = (Get-Date).AddMinutes(35)
  while ((Get-Date) -lt $deadline) {
    if (Ready ([pscustomobject]$state)) { Say 'READY: the endpoint answers. You can run the live demo now.'; return }
    $st = (Describe-Instance $state.instance_id).State.Name
    if ($st -ne 'running') { Say "The instance is $st. Something went wrong; run 'status' then 'down'."; return }
    Start-Sleep -Seconds 20
  }
  Say "Not ready after 35 minutes. Run 'status' to see the boot messages, or 'down' to stop paying."
}
