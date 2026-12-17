# Making the installers

A pushed version tag builds the installers on GitHub and drafts a release with them
(`.github/workflows/release.yml`):

    git tag v2.1.0 && git push origin v2.1.0

Then open the draft on the repository's Releases page, check the text (docs/install.md) and press **Publish**.
Actions > release > Run workflow builds the same files without a release (they are the run's artifacts).

| Script | Makes |
|---|---|
| `scripts/package/linux_appimage.sh` | `dist/Lamina-<version>-x86_64.AppImage` (Ubuntu 24.04 runner: glibc 2.39 and newer, x86-64-v3; conda-forge's Qt 6.10 through `LAMINA_QT_PREFIX`, so the GPU work runs on Vulkan) |
| `scripts/package/macos_pkg.sh` | `dist/Lamina-<version>-macOS-<arch>.pkg` (Homebrew's libraries, Qt by macdeployqt; Metal on arm64) |
| `scripts/package/windows_zip.sh` | `dist/Lamina-<version>-windows-x86_64.zip` (MSYS2 UCRT64 on the Windows runner; DLLs by ldd, Qt by windeployqt; Direct3D 11 for the GPU work) |
| `scripts/package/bundle_python.sh DIR` | a relocatable Python with numpy, scipy, h5py, matplotlib, psutil (uv, python-build-standalone) |
| `scripts/package/stage_tree.sh DIR` | the repository-shaped tree the app runs from, shared by all three |

Each takes `--version V`, `--python DIR` (the Python from bundle_python.sh), `--out DIR` and `--no-build`; run them
locally the same way. The app finds its tree through `Contents/Resources/repo-path` (macOS, relative to Resources)
or `LAMINA_REPO` (the AppImage's start hook), on Windows the folder `lamina-app.exe` is in, and reads `package.env` there at start: the figure root, the analysis
cache, the bundled Python and (macOS) wget, each only where the variable is not set already.

Oldest macOS: the release builds set `MACOSX_DEPLOYMENT_TARGET=15.0` and fail if any binary in the app asks for
more. Homebrew builds its libraries for the macOS it runs on, and macos-15 is GitHub's oldest Mac runner, so 15.0
is the floor; going lower means building Qt and the other libraries from source. A local build takes the Mac's own
major version (a .pkg made on macOS 27 needs 27).

The Mac installer is ad-hoc signed, not notarized: the first open of the `.pkg` needs **Open Anyway** in Privacy &
Security; the installed app then opens normally. Notarizing (no warning at all) needs an Apple Developer account
($99/year): sign the app with its Developer ID, `productsign` the .pkg and `xcrun notarytool submit --wait`.
