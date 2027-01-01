import { useEffect, useRef, useState } from 'react'
import mobile from 'is-mobile'
import { m } from '../paraglide/messages.js'
import { Button } from '~/components/ui/button'
import { Dialog, DialogContent, DialogFooter } from '~/components/ui/dialog'
import Chip from '~/icons/Chip'
import Github from '~/icons/Github'
import Linux from '~/icons/Linux'
import Mac from '~/icons/Mac'
import Windows from '~/icons/Windows'
import { findWindowsArm64Asset, isVersionOverride, release as latestRelease } from '~/lib/release'
import { onDownloadRequest } from '~/lib/download-intent'
import linuxInstallOptions from '~/lib/linux_install_options.json'
import CopyButton from './CopyButton'
import PostDownload from './PostDownload'
import SupportButton from './SupportButton'

type Platform = 'macos' | 'windows' | 'linux'

// The x64 build stays the default Windows download (one click, as before); the ARM64
// build is offered next to it. Prefer the explicit x64 asset so a future release whose
// asset list orders the ARM64 installer first cannot silently flip the default.
const windowsAsset =
	latestRelease.assets.find((asset) => asset.platform?.toLowerCase() === 'windows' && asset.arch === 'windows-x86_64') ??
	latestRelease.assets.find((asset) => asset.platform?.toLowerCase() === 'windows')
// Only offer ARM64 when the release actually contains its installer. Deriving a URL from
// the x64 asset would link to a file that does not exist.
const windowsArm64Asset = findWindowsArm64Asset(latestRelease.assets)
const macIntelAsset = latestRelease.assets.find((asset) => asset.platform?.toLowerCase() === 'macos' && asset.arch === 'darwin-x86_64')
const macSiliconAsset = latestRelease.assets.find((asset) => asset.platform?.toLowerCase() === 'macos' && asset.arch === 'darwin-aarch64')

function getOS(): Platform {
	const platform = navigator.platform?.toLowerCase()

	if (platform?.includes('win')) return 'windows'
	if (platform?.includes('linux')) return 'linux'

	return 'macos'
}

interface CtaProps {
	onOpenKofi: () => void
}

export default function Cta({ onOpenKofi }: CtaProps) {
	const [currentPlatform, setCurrentPlatform] = useState<Platform>('macos')
	const [macModalOpen, setMacModalOpen] = useState(false)
	const [mobileModalOpen, setMobileModalOpen] = useState(false)
	const [linuxModalOpen, setLinuxModalOpen] = useState(false)
	const [postDownloadOpen, setPostDownloadOpen] = useState(false)
	const [isMobile, setIsMobile] = useState(false)
	const [currentURL, setCurrentURL] = useState('')

	const asset = latestRelease.assets.find((releaseAsset) => releaseAsset.platform?.toLowerCase() === currentPlatform)

	const ctaClickRef = useRef<() => void>(() => {})

	useEffect(() => {
		setCurrentPlatform(getOS())
		setIsMobile(mobile() || window.screen.width < 480)
	}, [])

	// Another Download button on the page acts as if this one was clicked.
	useEffect(() => onDownloadRequest(() => ctaClickRef.current()), [])

	function ctaClick() {
		if (isMobile) {
			setCurrentURL(location.href)
			setMobileModalOpen(true)
			return
		}

		if (currentPlatform === 'macos') {
			setMacModalOpen(true)
			return
		}

		if (currentPlatform === 'windows') {
			window.open(windowsAsset?.url, '_blank')
			setPostDownloadOpen(true)
			return
		}

		if (currentPlatform === 'linux') {
			setLinuxModalOpen(true)
		}
	}

	ctaClickRef.current = ctaClick

	function changePlatform(platform: Platform) {
		setCurrentPlatform(platform)
		setCurrentURL(location.href)
	}

	return (
		<>
			<div id="download" className="flex scroll-mt-24 flex-col items-center gap-3 sm:flex-row sm:justify-center">
				{isMobile ? (
					<Button size="lg" className="rounded-none border-ink bg-signal text-on-signal shadow-hard-accent hover:bg-signal/90" onMouseDown={ctaClick}>
						{m.download()}
					</Button>
				) : currentPlatform === 'macos' ? (
					<Button
						size="lg"
						className="hidden rounded-none border-ink bg-signal text-on-signal shadow-hard-accent hover:bg-signal/90 lg:flex"
						onMouseDown={ctaClick}>
						<Mac className="size-[18px]" />
						{m['download-for']()}
						{asset?.platform}
					</Button>
				) : currentPlatform === 'windows' ? (
					<Button size="lg" className="hidden rounded-none border-ink bg-signal text-on-signal shadow-hard-accent hover:bg-signal/90 md:flex" asChild>
						<a href={windowsAsset?.url} onClick={() => setPostDownloadOpen(true)}>
							<Windows className="size-[18px]" />
							{m['download-for']()}
							{asset?.platform}
						</a>
					</Button>
				) : currentPlatform === 'linux' ? (
					<Button
						size="lg"
						className="hidden rounded-none border-ink bg-signal text-on-signal shadow-hard-accent hover:bg-signal/90 md:flex"
						onClick={() => setLinuxModalOpen(true)}>
						<Linux className="size-[18px]" />
						{m['download-for']()}
						{asset?.platform}
					</Button>
				) : null}

				<Button variant="outline" size="lg" asChild className="rounded-none border-line bg-paper text-ink shadow-hard-sm hover:bg-metal">
					<a href="https://github.com/christian98b/vibe" target="_blank" rel="noreferrer">
						<Github width="18" height="18" />
						{m['star-on-github']()}
					</a>
				</Button>
			</div>

			<div className="mt-6 flex flex-col items-center gap-2.5">
				<div className="flex items-center gap-1 rounded-none border border-line bg-paper p-1 shadow-hard-sm">
					<Button
						variant="ghost"
						size="icon-sm"
						aria-label="macOS"
						aria-pressed={currentPlatform === 'macos'}
						className={
							currentPlatform === 'macos'
								? 'size-11 rounded-none bg-metal text-ink'
								: 'size-11 rounded-none text-muted-ink hover:bg-metal hover:text-ink'
						}
						onMouseDown={() => changePlatform('macos')}>
						<Mac className="size-4" />
					</Button>
					<Button
						variant="ghost"
						size="icon-sm"
						aria-label="Windows"
						aria-pressed={currentPlatform === 'windows'}
						className={
							currentPlatform === 'windows'
								? 'size-11 rounded-none bg-metal text-ink'
								: 'size-11 rounded-none text-muted-ink hover:bg-metal hover:text-ink'
						}
						onClick={() => changePlatform('windows')}>
						<Windows className="size-4" />
					</Button>
					<Button
						variant="ghost"
						size="icon-sm"
						aria-label="Linux"
						aria-pressed={currentPlatform === 'linux'}
						className={
							currentPlatform === 'linux'
								? 'size-11 rounded-none bg-metal text-ink'
								: 'size-11 rounded-none text-muted-ink hover:bg-metal hover:text-ink'
						}
						onClick={() => changePlatform('linux')}>
						<Linux className="size-4" />
					</Button>
				</div>
				<span dir="ltr" className="text-center font-mono text-[11px] leading-none tracking-[0.08em] text-muted-ink">
					{latestRelease.version}
					{isVersionOverride && (
						<span
							dir="ltr"
							className="ms-2 inline-flex items-center rounded-none border border-line bg-metal px-1.5 py-px align-middle font-mono text-[9px] font-semibold tracking-[0.1em] text-ink uppercase">
							Beta
						</span>
					)}
				</span>
				{currentPlatform === 'windows' && windowsArm64Asset && (
					<span className="max-w-md text-center text-[12px] leading-relaxed text-muted-ink">
						{m['windows-arm64-note']()}{' '}
						<a
							href={windowsArm64Asset.url}
							onClick={() => setPostDownloadOpen(true)}
							className="rounded-none text-ink underline decoration-line underline-offset-4 transition-colors hover:decoration-ink focus-visible:ring-[3px] focus-visible:ring-ring focus-visible:outline-none">
							{m['windows-arm64-download']()}
						</a>
					</span>
				)}
			</div>

			<Dialog open={mobileModalOpen} onOpenChange={setMobileModalOpen}>
				<DialogContent className="w-[92vw] max-w-md rounded-none border-line bg-paper p-6 text-ink shadow-hard">
					<h3 className="text-center text-lg font-semibold tracking-[-0.03em] text-ink">{m['download-on-pc']()}</h3>
					<p className="py-4 text-center text-muted-ink">{m['available-for']()} macOS / Windows / Linux</p>
					<div className="flex justify-center">
						<Button className="rounded-none border-ink shadow-hard-sm" onClick={() => navigator.clipboard.writeText(currentURL)}>
							{m['copy-download-link']()}
						</Button>
					</div>
					<DialogFooter>
						<Button variant="ghost" className="rounded-none text-muted-ink hover:bg-metal hover:text-ink" onClick={() => setMobileModalOpen(false)}>
							{m.cancel()}
						</Button>
					</DialogFooter>
				</DialogContent>
			</Dialog>

			<Dialog open={macModalOpen} onOpenChange={setMacModalOpen}>
				<DialogContent className="w-[88vw] max-w-[88vw] rounded-none border-line bg-paper p-6 text-ink shadow-hard sm:!max-w-xl md:p-8">
					<h3 className="pe-8 text-[24px] font-semibold tracking-[-0.03em] text-ink md:text-[28px]">{m['download-for-mac']()}</h3>
					<p className="mt-1 text-[14px] text-muted-ink">{m['which-mac']()}</p>
					<div className="mt-6 grid gap-3 sm:grid-cols-2">
						{[
							{ asset: macSiliconAsset, label: m['apple-silicon'](), hint: m['apple-silicon-hint'](), icon: <Mac className="size-5" /> },
							{ asset: macIntelAsset, label: m.intel(), hint: m['intel-hint'](), icon: <Chip /> },
						].map((build) => (
							<a
								key={build.label}
								href={build.asset?.url}
								onClick={() => {
									setMacModalOpen(false)
									setPostDownloadOpen(true)
								}}
								className="group flex flex-col gap-3 rounded-none border border-line bg-paper p-5 text-ink shadow-hard-sm transition-[box-shadow,border-color] duration-150 hover:border-ink hover:bg-metal hover:shadow-hard focus-visible:ring-[3px] focus-visible:ring-ring focus-visible:outline-none">
								<span className="flex items-center gap-2 text-[16px] font-semibold text-ink">
									{build.icon}
									{build.label}
								</span>
								<span className="text-[13px] text-muted-ink">{build.hint}</span>
								<span className="mt-auto text-[13px] font-medium text-ink underline decoration-line underline-offset-4 group-hover:decoration-ink">
									{m.download()}
								</span>
							</a>
						))}
					</div>
				</DialogContent>
			</Dialog>

			<Dialog open={linuxModalOpen} onOpenChange={setLinuxModalOpen}>
				<DialogContent className="w-[88vw] max-w-[88vw] overflow-hidden rounded-none border-line bg-paper p-6 text-ink shadow-hard sm:!max-w-3xl md:p-8">
					<h3 className="pe-8 text-[24px] font-semibold tracking-[-0.03em] text-ink md:text-[28px]">{m['install-on-linux']()}</h3>
					<div className="mt-2 max-h-[70vh] overflow-y-auto pe-1">
						{linuxInstallOptions.map((option) => (
							<div key={option.title} className="mt-6 first:mt-2" dir="ltr">
								<div className="eyebrow mb-2 text-muted-ink">{option.title}</div>
								<div className="flex w-full items-center gap-1 overflow-x-auto rounded-none border border-line bg-metal pe-1 shadow-hard-sm">
									<code className="block flex-1 whitespace-nowrap p-3 font-mono text-[13px] text-ink">
										{option.command.replace('{tag}', latestRelease.version)}
									</code>
									<CopyButton text={option.command.replace('{tag}', latestRelease.version)} />
								</div>
							</div>
						))}
						<div className="mt-10 flex items-center justify-center">
							<SupportButton onOpenKofi={onOpenKofi} />
						</div>
					</div>
				</DialogContent>
			</Dialog>

			<PostDownload open={postDownloadOpen} onOpenChange={setPostDownloadOpen} onOpenKofi={onOpenKofi} />
		</>
	)
}
