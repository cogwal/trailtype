[Setup]
AppId=Cogwal.Trailtype.Preview
AppName=Trailtype Preview
AppVersion=0.2.0
AppPublisher=Cogwal
DefaultDirName={localappdata}\Programs\Trailtype Preview
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0
WizardStyle=modern
UninstallDisplayIcon={app}\Trailtype.exe
OutputDir=..\..\dist
OutputBaseFilename=Trailtype-Setup-x64
Compression=lzma2/fast
SolidCompression=no
SetupLogging=no
CloseApplications=yes
RestartApplications=no

[Files]
Source: "..\..\payload\*.exe"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\..\payload\*.dll"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\..\payload\model.ttlm"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\..\payload\dicts\*"; DestDir: "{app}\dicts"; Flags: ignoreversion
Source: "..\..\payload\llm.gguf"; DestDir: "{app}"; Flags: ignoreversion nocompression
Source: "ABOUT.txt"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\..\LICENSE"; DestDir: "{app}"; DestName: "LICENSE.txt"; Flags: ignoreversion
Source: "..\..\THIRD_PARTY_NOTICES.md"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\..\licenses\*"; DestDir: "{app}\licenses"; Flags: ignoreversion

[Icons]
Name: "{userprograms}\Trailtype Preview"; Filename: "{app}\Trailtype.exe"; WorkingDir: "{app}"
Name: "{userprograms}\Trailtype Live"; Filename: "{app}\TrailtypeLive.exe"; WorkingDir: "{app}"

[Run]
Filename: "{app}\Trailtype.exe"; Description: "Open Trailtype Preview"; Flags: nowait postinstall skipifsilent unchecked
