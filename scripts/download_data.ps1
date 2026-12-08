# Download the evaluation films (Blender Foundation, CC BY) and MSR-VTT 1k-A (about 2.9 GB in total).
Set-Location (Split-Path $PSScriptRoot)
New-Item -ItemType Directory -Force data\videos, data\msrvtt | Out-Null
$b = 'https://download.blender.org'
curl.exe -L -o data\videos\tears_of_steel.mov "$b/demo/movies/ToS/tears_of_steel_720p.mov"
curl.exe -L -o data\videos\tears_of_steel.srt "$b/demo/movies/ToS/subtitles/TOS-en.srt"
curl.exe -L -o data\videos\elephants_dream.mov "$b/ED/elephantsdream-720-h264-st-aac.mov"
curl.exe -L -o data\videos\bbb.zip "$b/peach/bigbuckbunny_movies/BigBuckBunny_640x360.m4v.zip"
Expand-Archive data\videos\bbb.zip -DestinationPath data\videos -Force
Move-Item -Force data\videos\BigBuckBunny_640x360.m4v data\videos\big_buck_bunny.m4v
Remove-Item data\videos\bbb.zip
$hf = 'https://huggingface.co/datasets/friedrichor/MSR-VTT/resolve/main'
curl.exe -L -o data\msrvtt\msrvtt_test_1k.json "$hf/msrvtt_test_1k.json"
curl.exe -L -o data\msrvtt\MSRVTT_Videos.zip "$hf/MSRVTT_Videos.zip"
