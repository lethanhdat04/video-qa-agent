# Index the three evaluation films, then add embeddings from the other CLIP models being compared.
Set-Location (Split-Path $PSScriptRoot)
$env:PYTHONIOENCODING = 'utf-8'
$py = '.venv\Scripts\python'
foreach ($v in 'tears_of_steel.mov', 'elephants_dream.mov', 'big_buck_bunny.m4v') {
    $t = Get-Date
    & $py -m vqa.cli ingest "data\videos\$v"
    "$v took $([int]((Get-Date) - $t).TotalSeconds)s"
}
foreach ($id in 'tears_of_steel', 'elephants_dream', 'big_buck_bunny') {
    foreach ($m in 'ViT-B-32-quickgelu:openai', 'ViT-B-16-SigLIP:webli') {
        & $py -m vqa.cli embed $id --clip $m
    }
}
'ALL DONE'
