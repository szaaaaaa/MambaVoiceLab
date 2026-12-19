# Development fixtures only. No human labels or acceptance recordings are created.
$ErrorActionPreference='Stop'
$dir=Join-Path (Split-Path -Parent $PSScriptRoot) 'data\eval_sets\computer_use\cu01-synthetic'
if (Test-Path -LiteralPath $dir) { throw 'Fixture directory already exists' }
Add-Type -AssemblyName System.Speech
$voice=New-Object System.Speech.Synthesis.SpeechSynthesizer
$voice.SelectVoiceByHints([System.Speech.Synthesis.VoiceGender]::Female,[System.Speech.Synthesis.VoiceAge]::NotSet,0,[cultureinfo]'zh-CN')
$format=New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo(16000,[System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen,[System.Speech.AudioFormat.AudioChannel]::Mono)
[IO.Directory]::CreateDirectory($dir) | Out-Null
$utf8=New-Object System.Text.UTF8Encoding($false)
$items=@(
  '请定位到波形与频谱|locate|A1','把词表与哈希查表移到视野里|locate|B1','去上采样与播放那一栏|locate|C5',
  '把图拉近一档|zoom|map|1.25','帮我缩小一级|zoom|map|0.8','往下滚一屏|scroll|main|1','向下，不对，向上滚一屏|scroll|main|-1',
  '恢复整张图的视图|reset|map','先别动了停下来|stop|motion','停止滚动|stop|motion',
  '给我跳到那里|clarify','帮我打开刚才那块|clarify','移到它的位置|clarify','定位一下这个|clarify',
  '跳到识别或者回答那一栏|clarify','去第一个或者第二个区域|clarify','放大还是缩小你选一个|clarify',
  '滚动一屏|clarify','把这张图调一级|clarify','帮我处理一下这个图|clarify',
  '不要把图缩小|ignore','不用回到全图|ignore','别把图放大|ignore',
  '他说向上滚一屏|ignore','我念的是回到全图这几个字|ignore','刚才他问能不能把图缩小|ignore',
  '今天有点冷|ignore','我知道了|ignore','嗯嗯|ignore','这样挺好的|ignore')
try {
  for($i=0;$i -lt $items.Count;$i++) {
    $parts=$items[$i].Split('|')
    $id='s{0:d2}' -f ($i+1)
    $file=Join-Path $dir "$id.wav"
    $voice.SetOutputToWaveFile($file,$format)
    $voice.Speak($parts[0])
    $voice.SetOutputToNull()
    $row=[ordered]@{sample_id=$id;group_id='synthetic';speaker_id=$voice.Voice.Name;state_id=$i%10;reference=$parts[0];audio="$id.wav";sha256=(Get-FileHash $file).Hash}
    $exec=$parts.Count -gt 2
    $gold=[ordered]@{sample_id=$id;decision=$parts[1];action=$null;target=$null;value=$null}
    if ($exec) {
      $gold.decision='execute'
      $gold.action=$parts[1]
      $gold.target=$parts[2]
      if ($parts.Count -eq 4) { $gold.value=[double]::Parse($parts[3],[cultureinfo]::InvariantCulture) }
    }
    [IO.File]::AppendAllText((Join-Path $dir 'manifest.jsonl'),($row|ConvertTo-Json -Compress)+[Environment]::NewLine,$utf8)
    [IO.File]::AppendAllText((Join-Path $dir 'gold.jsonl'),($gold|ConvertTo-Json -Compress)+[Environment]::NewLine,$utf8)
  }
} finally { $voice.Dispose() }
Write-Output $dir
