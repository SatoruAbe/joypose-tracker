param([switch]$RunTests)
$ErrorActionPreference = 'Stop'
python -m venv .venv
& .\.venv\Scripts\python.exe -m pip install --upgrade pip
& .\.venv\Scripts\python.exe -m pip install -r requirements.txt
if ($RunTests) { & .\.venv\Scripts\python.exe -m pytest -q }
