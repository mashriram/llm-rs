; Windows installer (Inno Setup). Built with: iscc /DVersion=2026.12.25 packaging\windows.iss
[Setup]
AppId={{7D0C3B52-5B0E-4C37-9C0C-2B1B0B0E6A11}
AppName=llm-rs
AppVersion={#Version}
AppPublisher=llm-rs developers
AppPublisherURL=https://github.com/mashriram/llm-rs
DefaultDirName={autopf}\llm-rs
DefaultGroupName=llm-rs
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog commandline
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
ChangesEnvironment=yes
LicenseFile=..\LICENSE
SourceDir=.
OutputDir=..\out
OutputBaseFilename=llm-rs-windows-x86_64-setup
Compression=lzma2
SolidCompression=yes

[Files]
Source: "..\dist\llm.exe"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\LICENSE"; DestDir: "{app}"
Source: "..\README.md"; DestDir: "{app}"

[Icons]
Name: "{group}\llm-rs"; Filename: "{app}\llm.exe"; Parameters: "ui --open"

[Code]
function PathRoot(): Integer;
begin
  if IsAdminInstallMode then Result := HKEY_LOCAL_MACHINE else Result := HKEY_CURRENT_USER;
end;

function PathKey(): String;
begin
  if IsAdminInstallMode then Result := 'SYSTEM\CurrentControlSet\Control\Session Manager\Environment' else Result := 'Environment';
end;

procedure CurStepChanged(Step: TSetupStep);
var Old: String;
begin
  if Step <> ssPostInstall then exit;
  if not RegQueryStringValue(PathRoot, PathKey, 'Path', Old) then Old := '';
  if Pos(';' + Lowercase(ExpandConstant('{app}')) + ';', ';' + Lowercase(Old) + ';') > 0 then exit;
  if (Old <> '') and (Old[Length(Old)] <> ';') then Old := Old + ';';
  RegWriteExpandStringValue(PathRoot, PathKey, 'Path', Old + ExpandConstant('{app}'));
end;

procedure CurUninstallStepChanged(Step: TUninstallStep);
var Old, All: String; At: Integer;
begin
  if Step <> usPostUninstall then exit;
  if not RegQueryStringValue(PathRoot, PathKey, 'Path', Old) then exit;
  All := ';' + Old + ';';
  At := Pos(';' + Lowercase(ExpandConstant('{app}')) + ';', Lowercase(All));
  if At = 0 then exit;
  Delete(All, At, Length(ExpandConstant('{app}')) + 1);
  RegWriteExpandStringValue(PathRoot, PathKey, 'Path', Copy(All, 2, Length(All) - 2));
end;
