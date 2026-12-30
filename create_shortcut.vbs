Set oWS = WScript.CreateObject("WScript.Shell")
sLinkFile = "C:\Users\spear\Desktop\Run Trading Agent.lnk"
Set oLink = oWS.CreateShortcut(sLinkFile)
oLink.TargetPath = "C:\TradingAgent\run.bat"
oLink.WorkingDirectory = "C:\TradingAgent"
oLink.Description = "The Grid Archive Pro Tier - Trading Agent"
oLink.IconLocation = "C:\Windows\System32\shell32.dll,22"
oLink.Save
WScript.Echo "Shortcut created on Desktop."
