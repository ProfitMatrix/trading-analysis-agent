Set oWS = WScript.CreateObject("WScript.Shell")
sLinkFile = "C:\Users\spear\Desktop\Run Strategy Finder.lnk"
Set oLink = oWS.CreateShortcut(sLinkFile)
oLink.TargetPath = "C:\TradingAgent\run_strategy_finder.bat"
oLink.WorkingDirectory = "C:\TradingAgent"
oLink.Description = "Open the Grid Archive Strategy Finder for XAUUSD research"
oLink.IconLocation = "C:\Windows\System32\shell32.dll,23"
oLink.Save
WScript.Echo "Strategy Finder shortcut created on Desktop."
