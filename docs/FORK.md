# Fork infrastructure on GitHub Pages

This fork uses `christian98b/vibe` and `https://christian98b.github.io/vibe/` for its
repository, releases, website, phone PWA, and updater channels. App identity,
author credits, funding links, model binaries, third-party tools, and translated
content are intentionally not rewritten.

The original bootstrap runbook is kept below for disaster recovery. The fork's
Pages site, updater channels, and first signed app release are already live; use
the current release procedure below instead of repeating the bootstrap steps.

## Current releases: Windows and Linux, each dual-architecture

The current pins are app `3.5.1`, server `v0.6.21`, and GGML
`libraries-ggml-v0.22.0-r11`. For each new release line:

1. Dispatch **Build Server Libs** and verify the four archives (Windows x64/ARM64,
   Linux x64/ARM64); dispatch with platform `linux` alone when only the Linux
   archives are missing, so the published Windows archives stay untouched. The
   Windows ARM64 recipe pins clang-cl's target and rejects non-ARM64 COFF objects
   before upload.
2. Push the `server-v*` tag and verify the four servers — Windows FFmpeg bundles,
   Linux raw binaries; the workflow builds all four natively and publishes the
   draft once every asset is uploaded.
3. Push `release-v*` at the current `main` tip. The app workflow tests the source,
   builds Windows x64/ARM64 and Linux x64/ARM64 sequentially, and merges the Windows
   architectures into `latest.json` (Linux ships no updater artifacts; its users
   update through deb/rpm/AUR). Do not push `main` while its verification job is
   running.
4. After all four app jobs pass, promote the release and generate the stable/beta
   channel metadata as shown in step 5 below. Verify all four Windows platform keys,
   both installer signatures, and the four Linux packages (deb/rpm, x64/ARM64)
   before calling the release complete.

## 1. Configure Actions

Add the updater private key and password as `TAURI_PRIVATE_KEY` and
`TAURI_KEY_PASSWORD`. The public key is already in `tauri.conf.json`.

Authenticode is optional. Set the `VIBE_SIGN_WINDOWS=true` repository variable only
if the Windows signing tunnel secrets `SIGN_TUNNEL_URL` and `SIGN_TUNNEL_SECRET`
are also configured. Without it, updater artifacts are still signed, but Windows
may show a SmartScreen warning on the initial installer.

Keep Pages disabled until step 5 so an infrastructure push cannot deploy an
incomplete site. The existing `website.yml` workflow performs the eventual deployment.

## 2. Bootstrap the pinned Windows server assets

The app now downloads sidecars from the fork. Mirror the pinned Windows installer
assets and the Linux x64 binary used by the verification job once; subsequent
server releases can be built by the fork. Run from the repository root in Git Bash:

```bash
mkdir -p plans/fork-migration/server-v0.6.19
gh release download server-v0.6.19 \
  --repo thewh1teagle/vibe \
  --pattern 'vibe-server-windows-amd64*' \
  --pattern 'vibe-server-linux-amd64' \
  --dir plans/fork-migration/server-v0.6.19

gh release create server-v0.6.19 \
  --repo christian98b/vibe \
  --verify-tag \
  --prerelease \
  --latest=false \
  --title 'Server v0.6.19' \
  --notes 'Bootstrap assets mirrored from thewh1teagle/vibe'

gh release upload server-v0.6.19 \
  plans/fork-migration/server-v0.6.19/* \
  --repo christian98b/vibe
```

Do not use `--clobber`: an existing asset should be investigated, not overwritten.
The macOS build tasks also point at the fork now; if macOS packaging is needed
later, mirror its assets from the same upstream release first (Linux is built
natively now, see the current release section above). The two macOS FFmpeg
archives referenced by `server/chorefile` similarly require migrating
`server-v0.6.17` before macOS packaging is used.

## 3. Publish the current GGML libraries before building the server

The pinned inputs identify `libraries-ggml-v0.22.0-r10`. That release did not exist
upstream at audit time, so there is nothing to mirror. Commit and merge the
infrastructure edits to `main` first: `upload-libs` refuses uncommitted `libs/`
changes and hashes the committed tree. Then build and publish the libraries from
the fork on each required platform. For the current Windows x64 scope:

```bash
export GH_REPO=christian98b/vibe
cd server
chore libs-tag    # confirm libraries-ggml-v0.22.0-r10
chore upload-libs
cd ..
```

`upload-libs` compiles and publishes a release. Review that effect before running
it. The first app release can use the mirrored `server-v0.6.19` sidecar without
this step; a new server build cannot.

## 4. Publish the first newly signed Windows app release

Add `i18n/changelog/3.5.0.md` and ensure the server assets from step 2 exist.
Then request the app release:

```bash
git fetch origin main
git tag release-v3.5.0 origin/main
git push origin release-v3.5.0
```

The workflow tests the source, builds Windows x64, and publishes a draft only
after the build succeeds. Do not copy an old app installer or its updater
signatures: the first fork app release must be built with the new updater key.
Existing installations need to install that build manually once before they can
trust subsequent updates signed by the new key.

For the initial website download metadata, promote the release when it is ready:

```bash
gh release edit v3.5.0 --repo christian98b/vibe --prerelease=false --latest
```

## 5. Generate channel metadata and deploy Pages

After the app release and its `latest.json` exist, open the fork's GitHub settings,
select **Pages → Build and deployment → Source → GitHub Actions**, and then run:

```bash
uv run scripts/channel.py 3.5.0 --channel stable
uv run scripts/website_links.py
git add website/public/updater website/src/lib/latest_release.json
git commit -m "Publish v3.5.0 update channel"
git push origin main
```

The push triggers `website.yml`. If it does not, start it explicitly:

```bash
gh workflow run website.yml --repo christian98b/vibe --ref main
```

Verify the deployed infrastructure:

```bash
curl -f https://christian98b.github.io/vibe/updater/stable.json
curl -f https://christian98b.github.io/vibe/models.json
curl -f https://christian98b.github.io/vibe/phone/
```

Confirm that the channel version is `3.5.0`, its download URLs point to
`christian98b/vibe`, and its signatures verify with the public key in
`tauri.conf.json`. Keep existing installations on manual installation until they
contain that key.

## Push-event troubleshooting

If a tag or branch push does not start Actions, retry it with the GitHub CLI
identity instead of the stored Git credential:

```bash
git -c credential.helper='!f() { echo username=christian98b; echo password=$(gh auth token); }; f' push origin <ref>
```

The stored credential in the migration environment suppressed push events; the
explicit CLI identity triggered them. This prints no token in the command or its
output. Never paste a token into documentation or chat.
