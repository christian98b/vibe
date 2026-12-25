!macro StopSidecarBeforeInstall SIDECAR_NAME
    ${If} ${FileExists} "$INSTDIR\${SIDECAR_NAME}"
        ; taskkill is part of Windows and works when PowerShell script execution
        ; is disabled. Restrict this to upgrades so a fresh install never stops
        ; an unrelated process that happens to use the same executable name.
        nsExec::ExecToStack '"$SYSDIR\taskkill.exe" /F /T /IM "${SIDECAR_NAME}"'
        Pop $0
        Pop $1
        DetailPrint "taskkill ${SIDECAR_NAME} result: $0 $1"
        Sleep 500

        ; Check that the old file's lock is gone WITHOUT deleting it. This hook runs
        ; before the installer has asked whether Vibe itself is still running, and
        ; before it has copied anything: deleting the engine here meant that an
        ; install the user then cancelled (or that failed later) left a Vibe with no
        ; engine at all (#1354, #1768). Opening the file for append fails while the
        ; process still holds it and changes nothing when it does not; the installer
        ; overwrites the file itself a few steps later.
        ClearErrors
        FileOpen $0 "$INSTDIR\${SIDECAR_NAME}" a
        ${If} ${Errors}
            ; The process can take a moment to go after taskkill: one more try.
            Sleep 2000
            ClearErrors
            FileOpen $0 "$INSTDIR\${SIDECAR_NAME}" a
        ${EndIf}
        ${If} ${Errors}
            ; Nothing has been removed or replaced yet, so aborting leaves the
            ; installed Vibe exactly as it was.
            MessageBox MB_OK|MB_ICONSTOP "Vibe could not replace ${SIDECAR_NAME} because it is still in use. Close Vibe and its background processes, then run the installer again."
            Abort "The existing ${SIDECAR_NAME} is still locked"
        ${Else}
            FileClose $0
        ${EndIf}
    ${EndIf}
!macroend

!macro NSIS_HOOK_PREINSTALL
    ; Keep one entry per bundled sidecar that can outlive the main application.
    !insertmacro StopSidecarBeforeInstall "vibe-server.exe"
    ; Installs before 3.1.11 shipped the engine as sona.exe; an upgrade must stop it too.
    !insertmacro StopSidecarBeforeInstall "sona.exe"
!macroend

!macro NSIS_HOOK_POSTINSTALL
    ; sona.exe is not part of this version, so nothing overwrites it. Remove the
    ; leftover only now, when the new engine is in place.
    Delete "$INSTDIR\sona.exe"
!macroend

Section
    ; The runtime we need is 14.40 or newer. MSVC 17.10 made std::mutex's constructor
    ; constexpr, so a binary built with it faults inside an older MSVCP140.dll -- an
    ; access violation with no output, which is what #1403 and #1345 report.
    ;
    ; "Installed" is 1 for any VC++ 2015-2022 runtime, so checking only that leaves a
    ; machine with 14.24 believing it is fine. Read the version out of the same key.
    ;
    ; Which runtime the payload needs depends on the install arch, not the OS arch:
    ; an x64 install on a WoA device runs emulated and needs the x64 runtime, a
    ; native ARM64 install needs the ARM64 one. tauri-bundler names the installer
    ; <product>_<version>_<arch>-setup.exe, so the filename carries the arch; for a
    ; renamed installer fall back to the OS arch (on WoA the native payload is ARM64,
    ; anywhere else it is x64 -- the pre-port behavior). $R9 holds the arch.
    StrCpy $R9 "x64"
    ${StrLoc} $R8 $EXEFILE "_arm64-" ">"
    ${If} $R8 != ""
        StrCpy $R9 "arm64"
    ${Else}
        ${StrLoc} $R8 $EXEFILE "_x64-" ">"
        ${If} $R8 == ""
            ${If} ${IsNativeARM64}
                StrCpy $R9 "arm64"
            ${EndIf}
        ${EndIf}
    ${EndIf}
    DetailPrint "install arch: $R9"

    ; The x86 installer stub reads the 32-bit registry view, where the redist
    ; registers its key (verified on WoA for arm64 and on x64 Windows for x64).
    ReadRegStr $0 HKLM "SOFTWARE\Wow6432Node\Microsoft\VisualStudio\14.0\VC\Runtimes\$R9" "Installed"
    ReadRegDWORD $2 HKLM "SOFTWARE\Wow6432Node\Microsoft\VisualStudio\14.0\VC\Runtimes\$R9" "Major"
    ReadRegDWORD $3 HKLM "SOFTWARE\Wow6432Node\Microsoft\VisualStudio\14.0\VC\Runtimes\$R9" "Minor"

    ; $4 marks whether a runtime is already present: an upgrade that fails leaves the
    ; machine no worse than it was, so it must not abort an otherwise fine install.
    ; A missing runtime is different -- the app cannot start at all without it.
    StrCpy $4 "0"
    ${If} $0 == ""
        StrCpy $R0 "1"
        DetailPrint "vc_redist.$R9 not found, installing."
    ${Else}
        StrCpy $4 "1"
        ${If} $2 < 14
        ${OrIf} $2 == 14
            ${AndIf} $3 < 40
            StrCpy $R0 "1"
            DetailPrint "vc_redist.$R9 $2.$3 is older than 14.40, upgrading."
        ${Else}
            StrCpy $R0 "0"
            DetailPrint "vc_redist.$R9 $2.$3 is recent enough, skipping."
        ${EndIf}
    ${EndIf}

    ${If} $R0 == "1"
        StrCpy $0 "https://aka.ms/vs/17/release/vc_redist.$R9.exe"
        StrCpy $1 "$TEMP\vc_redist.$R9.exe"

        NSISdl::download $0 $1
        Pop $0
        ${If} $0 == "success"
            DetailPrint "vc_redist downloaded successfully"
            ExecWait '"$1" /install /passive /norestart' $0
            ${If} $0 == 0
                DetailPrint "vc_redist installation completed successfully"
            ${ElseIf} $0 == 3010
                ; ERROR_SUCCESS_REBOOT_REQUIRED: the runtime is installed and takes
                ; effect after Windows restarts. That is a success, not a failure: it
                ; used to abort a first install, and to be logged as a failed upgrade.
                DetailPrint "vc_redist installed; restart Windows to finish (exit code 3010)"
            ${ElseIf} $4 == "1"
                DetailPrint "vc_redist upgrade failed ($0), keeping the existing runtime"
            ${Else}
                DetailPrint "vc_redist installation failed"
                Call InstallFailed
                Abort "vc_redist installation failed, aborting process"
            ${EndIf}
        ${ElseIf} $4 == "1"
            DetailPrint "vc_redist download failed, keeping the existing runtime"
        ${Else}
            DetailPrint "vc_redist failed to download"
            Call InstallFailed
            Abort "vc_redist download failed, aborting installation"
        ${EndIf}
    ${EndIf}
SectionEnd


Function InstallFailed
    DetailPrint "vc_redist failed to download"
    ; Show a message box to inform the user
    MessageBox MB_OK|MB_ICONEXCLAMATION "Failed to download VC++ Redistributable. Please download and install it manually. Click OK to open the URL to download."
    ; Open the URL in the default browser. $R9 still holds the install arch.
    ExecShell "open" "https://aka.ms/vs/17/release/vc_redist.$R9.exe"
FunctionEnd
