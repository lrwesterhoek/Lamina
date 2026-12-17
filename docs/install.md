# Installing Lamina

Download the file for your computer from the release's **Assets** below. Nothing else needs installing: the app,
the DTFE and PS-DTFE programs, the analysis tools and a Python for the figures are all inside.

| Computer | File |
|---|---|
| Mac with Apple Silicon (M1 and later) | `Lamina-<version>-macOS-arm64.pkg` |
| Mac with an Intel processor | `Lamina-<version>-macOS-x86_64.pkg` |
| Linux PC (x86-64) | `Lamina-<version>-x86_64.AppImage` |
| Windows 10 or 11 PC (64-bit) | `Lamina-<version>-windows-x86_64.zip` |

Not sure which Mac you have? Apple menu > About This Mac: "Chip: Apple M…" is Apple Silicon, "Processor: … Intel" is
Intel. The Mac installers need the macOS version named on the release (macOS 15 Sequoia or later).

## Mac

1. Double-click the `.pkg`. macOS says it cannot check it for malicious software (Lamina is not signed with a paid
   Apple developer certificate). Click **Done**.
2. Open **System Settings > Privacy & Security**, scroll down to "Lamina-….pkg was blocked" and click
   **Open Anyway**, then confirm with your password.
3. Follow the installer. Lamina is now in your Applications folder and opens like any other app; this step is not
   needed again for the app itself.

When Lamina first reads a folder in Documents, on iCloud Drive or on an external drive, macOS asks whether it may:
click **Allow**. To remove Lamina, drag it from Applications to the Bin.

## Linux

1. Make the file runnable: right-click > Properties > Permissions > "Allow executing file as program", or in a
   terminal `chmod +x Lamina-*-x86_64.AppImage`.
2. Double-click it (or run `./Lamina-*-x86_64.AppImage`).

It runs on distributions from 2024 on (glibc 2.39: Ubuntu 24.04, Debian 13, Fedora 40, Linux Mint 22 and later) and
needs a processor with AVX2 (about 2015 or later). If it says FUSE is missing, run it as
`./Lamina-*-x86_64.AppImage --appimage-extract-and-run`. To remove it, delete the file.

The 3D view and the app's GPU work use the graphics card through Vulkan when a Vulkan driver is installed (most
desktops have one; on Ubuntu `sudo apt install mesa-vulkan-drivers`); without one the app does that work on the
CPU, only slower. DTFE and PS-DTFE run on the CPU on Linux.

## Windows

1. Right-click the zip > **Extract All**, into a folder you can write (Documents, not Program Files).
2. Open the `Lamina` folder and double-click `lamina-app.exe`. If Windows says it protected your PC (Lamina is not
   signed), click **More info > Run anyway**.

It needs a processor with AVX2 (about 2015 or later). To remove it, delete the folder. More: docs/windows.md.

## What a run needs

Before each run the app's **Checks** and estimate say what it will write and whether it fits, and a run stops
before writing anything when the disk is too small. The grids are large: one 1024³ float32 grid is 4.3 GB per component, and a
PS-DTFE run at 1024³ also writes its mean-field grids (divergence, shear, vorticity, gradient: about 77 GB per
snapshot; the optional fields and stream-average twins, ticked in the Grids and Pipeline tabs, add their own size).
Keep the data folder on a fast disk with room to spare. On a Mac with Apple Silicon, DTFE and PS-DTFE use the GPU
(Metal); on an Intel Mac they run on the CPU.

## Where Lamina keeps things

Figures go to `~/Lamina/figures` and the analysis caches to `~/Library/Caches/lamina` (Mac), `~/.cache/lamina`
(Linux) or `%LOCALAPPDATA%\Lamina\cache` (Windows), unless you set `LAMINA_FIGURES_ROOT` or
`LAMINA_ANALYSIS_CACHE` (docs/environment.md). The grids your runs make go to the data folder you choose in the app's Setup.

Building from source instead: docs/building.md. Making these installers: docs/packaging.md.
