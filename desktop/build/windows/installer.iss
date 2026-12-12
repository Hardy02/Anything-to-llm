; Inno Setup script for the Windows installer. build.py passes AppVersion, SourceDir and OutDir.
#define AppName "Anything to LLM"

[Setup]
AppId={{7B0C2F7E-3B7D-4C59-9E0B-A1F1C2D3E4F5}
AppName={#AppName}
AppVersion={#AppVersion}
AppPublisher=Anything to LLM
AppPublisherURL=https://github.com/Hardy02/Anything-to-llm
DefaultDirName={localappdata}\Programs\{#AppName}
DefaultGroupName={#AppName}
DisableProgramGroupPage=yes
; Installs for the current user only, so no administrator password is needed,
; and the app can later add GPU support to its own folder.
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
OutputDir={#OutDir}
OutputBaseFilename=AnythingToLLM-Setup-Windows-x64
SetupIconFile={#SourceDir}\icon.ico
UninstallDisplayIcon={app}\icon.ico
UninstallDisplayName={#AppName}
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern
DiskSpanning=no

[Tasks]
Name: "desktopicon"; Description: "Make a desktop shortcut"; GroupDescription: "Shortcuts:"

[Files]
Source: "{#SourceDir}\*"; DestDir: "{app}"; Flags: recursesubdirs createallsubdirs ignoreversion

[Icons]
Name: "{autoprograms}\{#AppName}"; Filename: "{app}\python\pythonw.exe"; Parameters: "-m anything_llm"; WorkingDir: "{app}"; IconFilename: "{app}\icon.ico"; Comment: "Train your own language model"
Name: "{autodesktop}\{#AppName}"; Filename: "{app}\python\pythonw.exe"; Parameters: "-m anything_llm"; WorkingDir: "{app}"; IconFilename: "{app}\icon.ico"; Tasks: desktopicon

[Run]
Filename: "{app}\python\pythonw.exe"; Parameters: "-m anything_llm"; WorkingDir: "{app}"; Description: "Start {#AppName} now"; Flags: nowait postinstall skipifsilent

[UninstallRun]
; Close the app if it is running, so its files can be removed.
Filename: "powershell.exe"; Parameters: "-NoProfile -ExecutionPolicy Bypass -Command ""Get-Process python,pythonw -ErrorAction SilentlyContinue | Where-Object {{ $_.Path -like '{app}\*' }} | Stop-Process -Force"""; Flags: runhidden; RunOnceId: "StopApp"

[UninstallDelete]
; GPU support is added to the app folder after installation, so remove the whole folder.
Type: filesandordirs; Name: "{app}"

[Messages]
FinishedLabel=Setup has installed [name].%n%nIt opens in your web browser, but it runs only on this computer and works offline. Your models are saved in the "Anything to LLM" folder in your user folder, and are kept if you uninstall the app.
