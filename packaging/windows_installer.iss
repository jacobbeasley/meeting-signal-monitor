; Inno Setup Script for Meeting Signal Monitor (Windows 10/11 x64)
; Build locally via: packaging\build_installer.ps1 (requires Inno Setup 6 `iscc.exe`)

#define MyAppName "Meeting Signal Monitor"
#define MyAppVersion "3.0.0"
#define MyAppPublisher "Meeting Signal Monitor Contributors"
#define MyAppURL "https://github.com/jacobbeasley/meeting-signal-monitor"
#define MyAppExeName "MeetingSignalMonitor.exe"

[Setup]
AppId={{8D62A13F-7C91-4431-9B18-4D90C4C71E22}
AppName={#MyAppName}
AppVersion={#MyAppVersion}
AppPublisher={#MyAppPublisher}
AppPublisherURL={#MyAppURL}
AppSupportURL={#MyAppURL}/issues
DefaultDirName={autopf}\{#MyAppName}
DefaultGroupName={#MyAppName}
LicenseFile=..\LICENSE
OutputDir=..\dist\installers
OutputBaseFilename=MeetingSignalMonitor-Setup-{#MyAppVersion}-win64
Compression=lzma2/normal
SolidCompression=yes
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
PrivilegesRequired=lowest
WizardStyle=modern

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: unchecked

[Files]
Source: "..\dist\MeetingSignalMonitor\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"
Name: "{group}\Uninstall {#MyAppName}"; Filename: "{uninstallexe}"
Name: "{autodesktop}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; Tasks: desktopicon

[Run]
Filename: "{app}\{#MyAppExeName}"; Description: "{cm:LaunchProgram,{#StringChange(MyAppName, '&', '&&')}}"; Flags: nowait postinstall skipifsilent
