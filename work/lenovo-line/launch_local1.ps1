$r = "~\Downloads\ML-Competitions\sharechat-recsys"
$w = "$r\work\lenovo-line"
$cmd = "cmd /c cd /d `"$w`" && `"$r\.venv-local\Scripts\python.exe`" train_local1.py > train_local1.log 2> train_local1.err.log"
$res = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{ CommandLine = $cmd }
Write-Output ("PID=" + $res.ProcessId + " ret=" + $res.ReturnValue)
