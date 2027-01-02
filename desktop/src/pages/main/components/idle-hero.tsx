import { AnimatePresence, motion } from 'framer-motion'
import { FolderOpen, Link2, Mic, Plus, Upload, X } from 'lucide-react'
import { siFacebook, siInstagram, siTiktok, siX, siYoutube } from 'simple-icons'
import { useEffect } from 'react'
import { m } from '~/paraglide/messages.js'
import AudioDeviceInput from '~/components/audio-device-input'
import { Button } from '~/components/ui/button'
import { Input } from '~/components/ui/input'
import { ShortcutHint } from '~/components/shortcut-hint'
import { Spinner } from '~/components/ui/spinner'
import { Tooltip, TooltipContent, TooltipTrigger } from '~/components/ui/tooltip'
import { ariaShortcut, type AppShortcut } from '~/lib/app-shortcut'
import { cn } from '~/lib/style'
import { parseMediaLinks } from '~/lib/ytdlp'
import { useRecordingController } from '~/providers/recording'
import { useSession, type IdlePanel } from '../session'
import QuietRow from './quiet-row'
import RecordLive from './record-live'

/** One segment of the joined source switcher: icon-only keys, the active one reads as raised. */
function Segment({
	active,
	label,
	shortcut,
	onClick,
	children,
}: {
	active?: boolean
	label: string
	shortcut?: AppShortcut
	onClick: () => void
	children: React.ReactNode
}) {
	return (
		<Tooltip>
			<TooltipTrigger asChild>
				<button
					type="button"
					aria-pressed={active}
					aria-label={label}
					onClick={onClick}
					className={cn(
						'inline-flex h-10 w-14 cursor-pointer items-center justify-center transition-colors duration-150',
						active ? 'bg-paper text-ink shadow-hard-sm' : 'text-muted-ink hover:text-ink',
					)}>
					{children}
				</button>
			</TooltipTrigger>
			<TooltipContent side="bottom">
				{label}
				{shortcut && <ShortcutHint name={shortcut} />}
			</TooltipContent>
		</Tooltip>
	)
}

function RecordPanel() {
	const { recording, preference } = useSession()
	const controller = useRecordingController()

	useEffect(() => {
		// The recording hook loads audio devices for this tab only.
		preference.setHomeTab('record')
		// While this panel is on screen it is the recording's controls; elsewhere the compact bar is.
		controller.setPanelVisible(true)
		return () => controller.setPanelVisible(false)
	}, [])

	if (recording.phase === 'recording' || recording.phase === 'saving') return <RecordLive />

	return (
		// Device labels become eyebrows and the triggers drop to h-10 so the panel stays a compact
		// tool row instead of a form. Restyled from here to keep AudioDeviceInput's API untouched.
		<div
			className={cn(
				'flex w-full flex-col gap-5 py-2.5',
				'[&_label]:font-mono [&_label]:text-[11px] [&_label]:font-medium [&_label]:tracking-[0.08em] [&_label]:text-muted-ink [&_label]:uppercase',
			)}>
			<div className="grid grid-cols-1 gap-3 sm:grid-cols-2 [&>div]:space-y-1.5 [&_button]:h-10">
				<AudioDeviceInput type="input" devices={recording.devices} device={recording.inputDevice} setDevice={recording.setInputDevice} />
				<AudioDeviceInput
					type="output"
					devices={recording.devices}
					device={recording.outputDevice}
					setDevice={recording.setOutputDevice}
					disabled={recording.systemAudioUnavailable}
					hint={recording.systemAudioUnavailable ? m.recordingSystemAudioNeedsSoundServer() : undefined}
				/>
			</div>
			<Button
				onClick={() => void recording.startRecord()}
				disabled={!preference.modelPath || recording.phase === 'starting' || (!recording.inputDevice && !recording.outputDevice)}
				className="h-10 w-full disabled:opacity-40">
				{recording.phase === 'starting' ? <Spinner className="h-4 w-4" /> : <Mic className="h-4 w-4" />}
				{preference.autoTranscribeAfterRecording ? m.startRecord() : m.startRecording()}
			</Button>
		</div>
	)
}

// Bundled monochrome brand marks of the most-used yt-dlp sources — fills the panel with a
// "works with" row instead of dead space. Rendered tiny and muted so it stays quiet.
const linkSources: { title: string; path: string }[] = [
	{ title: siYoutube.title, path: siYoutube.path },
	{ title: siTiktok.title, path: siTiktok.path },
	{ title: siInstagram.title, path: siInstagram.path },
	{ title: siX.title, path: siX.path },
	{ title: siFacebook.title, path: siFacebook.path },
]

function LinkPanel() {
	const { link, preference } = useSession()

	if (link.downloadingAudio) {
		const preparing = link.jsRuntimeProgress !== null
		const percent = link.jsRuntimeProgress ?? link.ytdlpProgress ?? 0
		// yt-dlp reports nothing until the stream starts; show motion rather than a stuck 0%.
		const started = percent > 0
		return (
			<div className="flex w-full flex-col items-center gap-4 py-2.5">
				<span className="flex h-12 w-12 items-center justify-center border border-line bg-paper text-ink shadow-hard-sm">
					<Link2 className="h-5 w-5" />
				</span>

				<div className="w-full max-w-sm space-y-2">
					<div className="flex items-baseline justify-between gap-3">
						<span className="truncate text-[13px] font-medium text-ink">
							{preparing ? m.downloadingJsRuntime() : m.downloading({ progress: String(percent) })}
						</span>
						<span className="shrink-0 font-mono text-[12px] tabular-nums text-muted-ink">{started ? `${percent}%` : '—'}</span>
					</div>

					<div className="h-1.5 w-full overflow-hidden border border-line bg-metal">
						{started ? (
							<div className="signal-bar h-full transition-[width] duration-300 ease-out" style={{ width: `${percent}%` }} />
						) : (
							// Indeterminate: a short bar sweeping the track while we wait for the first byte.
							<div className="download-sweep signal-bar h-full w-1/3" />
						)}
					</div>

					{link.batch && (
						<p dir="ltr" className="truncate text-center text-[12px] text-muted-foreground/80">
							{link.batch.total > 1 && (
								<span className="me-2 font-medium text-muted-foreground">
									{m.linkOfTotal({ current: String(link.batch.index + 1), total: String(link.batch.total) })}
								</span>
							)}
							{link.batch.url}
						</p>
					)}
				</div>

				<Button
					variant="ghost"
					size="sm"
					onClick={() => link.cancelYtDlpDownload()}
					className="h-8 px-4 text-[13px] font-medium text-muted-ink hover:bg-destructive/10 hover:text-destructive">
					{m.cancel()}
				</Button>
			</div>
		)
	}

	return (
		<motion.div layout className="flex w-full flex-col items-center gap-5 py-2.5">
			<motion.div layout="position" className="flex w-full items-center gap-3">
				<div className="relative min-w-0 flex-1">
					<Input
						type="text"
						value={link.audioUrl}
						onChange={(event) => link.setAudioUrl(event.target.value)}
						onKeyDown={(event) => (event.key === 'Enter' ? void link.downloadAudio() : null)}
						// Several links pasted together go straight into the list; one stays in the box.
						onPaste={(event) => {
							const pasted = event.clipboardData.getData('text')
							if (parseMediaLinks(pasted).length < 2) return
							event.preventDefault()
							link.queueLinks(`${link.audioUrl} ${pasted}`)
						}}
						// Short enough to stay fully readable when the window is narrow.
						placeholder={link.queuedLinks.length ? m.pasteAnotherLink() : m.pasteMediaLink()}
						className={cn('h-10 min-w-0 px-3.5 text-sm', link.audioUrl && 'pe-10')}
					/>
					{/* The way to build a list by hand: park this link and type the next one. */}
					{link.audioUrl && (
						<Tooltip>
							<TooltipTrigger asChild>
								<button
									type="button"
									aria-label={m.addLink()}
									onClick={() => link.queueLinks()}
									className="absolute end-1.5 top-1/2 flex h-7 w-7 -translate-y-1/2 cursor-pointer items-center justify-center rounded-lg text-muted-foreground transition-colors duration-150 hover:bg-muted hover:text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring/80">
									<Plus className="h-4 w-4" />
								</button>
							</TooltipTrigger>
							<TooltipContent>{m.addLink()}</TooltipContent>
						</Tooltip>
					)}
				</div>
				<Button
					onClick={() => link.downloadAudio()}
					disabled={!preference.modelPath || link.pendingLinks.length === 0}
					// Wide enough for the count, so the box beside it never changes size.
					className="h-10 w-32 shrink-0 px-4 disabled:opacity-40">
					{m.transcribe()}
					{link.pendingLinks.length > 1 && (
						<span className="bg-on-signal/20 px-1.5 font-mono text-[11px] font-semibold tabular-nums">{link.pendingLinks.length}</span>
					)}
				</Button>
			</motion.div>

			{/* Links waiting their turn, each removable until the run starts. The list keeps the */}
			{/* card's width and scrolls vertically once it holds more than a few, so nothing else */}
			{/* moves; rows slide in and out, and the card's own re-centring is animated with them. */}
			<AnimatePresence initial={false}>
				{link.queuedLinks.length > 0 && (
					<motion.ul key="queued-links" layout className="flex max-h-28 w-full flex-col gap-1 overflow-y-auto overscroll-contain">
						<AnimatePresence initial={false}>
							{link.queuedLinks.map((url, index) => (
								<motion.li
									key={url}
									layout
									initial={{ height: 0, opacity: 0 }}
									animate={{ height: 'auto', opacity: 1 }}
									exit={{ height: 0, opacity: 0 }}
									transition={{ duration: 0.18, ease: 'easeOut' }}
									className="group shrink-0 overflow-hidden text-[13px] text-muted-ink transition-colors duration-150 hover:bg-metal/60">
									<div className="flex items-center gap-2.5 px-2 py-1">
										<span aria-hidden className="w-5 shrink-0 font-mono text-[10px] tabular-nums text-muted-ink/60">
											{String(index + 1).padStart(2, '0')}
										</span>
										<Link2 className="h-3.5 w-3.5 shrink-0 text-muted-ink/70" />
										<span dir="ltr" className="min-w-0 flex-1 truncate text-start text-ink/90">
											{url}
										</span>
										<button
											type="button"
											aria-label={m.removeLink()}
											onClick={() => link.removeQueuedLink(url)}
											className="flex h-6 w-6 shrink-0 cursor-pointer items-center justify-center rounded-md opacity-0 transition-opacity duration-150 group-hover:opacity-100 hover:bg-muted hover:text-foreground focus-visible:opacity-100 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring/80">
											<X className="h-3.5 w-3.5" />
										</button>
									</div>
								</motion.li>
							))}
						</AnimatePresence>
					</motion.ul>
				)}
			</AnimatePresence>

			<motion.div layout="position" className="flex flex-col items-center gap-3">
				<p className="font-mono text-[11px] font-medium tracking-[0.08em] text-muted-ink uppercase">{m.worksWith()}</p>
				<div className="flex flex-wrap items-center justify-center gap-x-5 gap-y-3 text-muted-foreground/70">
					{linkSources.map((source) => (
						<Tooltip key={source.title}>
							<TooltipTrigger asChild>
								<svg
									viewBox="0 0 24 24"
									aria-label={source.title}
									role="img"
									className="h-[18px] w-[18px] transition-colors duration-150 hover:text-foreground">
									<path d={source.path} fill="currentColor" />
								</svg>
							</TooltipTrigger>
							<TooltipContent side="bottom">{source.title}</TooltipContent>
						</Tooltip>
					))}
					<span className="text-[12px] text-muted-foreground/70">{m.moreSources()}</span>
				</div>
			</motion.div>
		</motion.div>
	)
}

export default function IdleHero() {
	const { dragging, browse, collectingFolder, panel, setPanel, link } = useSession()

	function selectPanel(next: IdlePanel) {
		// A live recording no longer pins this tab: Stop follows the user in the recording bar (#1772).
		if (next === panel) return
		setPanel(next)
		if (next === 'link') void link.switchToLinkTab()
	}

	return (
		// One optical column: pills, active source and quiet row all span max-w-xl with a 20px rhythm.
		// The extra bottom padding lifts the column above the true centre — optically centred reads better.
		<div className="mx-auto flex w-full max-w-xl flex-1 flex-col justify-center gap-5 px-6 pt-4 pb-[30vh]">
			{/* Joined source switcher: one control, three keys; the active source replaces the drop area. */}
			<div className="mx-auto inline-flex items-center gap-1 border border-line bg-metal p-1 shadow-hard-sm">
				<Segment active={panel === 'none'} label={m.fromFile()} shortcut="open" onClick={() => selectPanel('none')}>
					<FolderOpen className="h-[18px] w-[18px]" />
				</Segment>
				<Segment active={panel === 'record'} label={m.record()} onClick={() => selectPanel('record')}>
					<Mic className="h-[18px] w-[18px]" />
				</Segment>
				<Segment active={panel === 'link'} label={m.fromLink()} onClick={() => selectPanel('link')}>
					<Link2 className="h-[18px] w-[18px]" />
				</Segment>
			</div>

			{/* Fixed-height slot sized to the drop zone so switching sources never moves the pills or the quiet row. */}
			<div className="flex min-h-[220px] w-full flex-col justify-center">
				<AnimatePresence mode="wait" initial={false}>
					{panel === 'none' ? (
						<motion.button
							key="drop"
							type="button"
							aria-keyshortcuts={ariaShortcut('open')}
							onClick={() => void browse()}
							initial={{ opacity: 0, y: 6 }}
							animate={{ opacity: 1, y: 0 }}
							exit={{ opacity: 0, y: -6 }}
							transition={{ duration: 0.18, ease: 'easeOut' }}
							className={cn(
								'group relative cursor-pointer border-2 border-dashed transition-[background-color,border-color,box-shadow] duration-150',
								dragging
									? 'border-signal bg-signal/5 shadow-hard-accent'
									: 'border-line bg-paper shadow-hard hover:border-muted-ink hover:bg-metal/40',
							)}>
							{/* Drag feedback is a solid Signal border, tint and hard accent shadow — no gradient overlay. */}
							<div className="relative flex flex-col items-center gap-3.5 px-8 py-12 text-center">
								<span className="flex h-12 w-12 items-center justify-center border border-line bg-metal text-ink shadow-hard-sm">
									{collectingFolder ? <Spinner className="h-5 w-5" /> : <Upload className="h-5 w-5" />}
								</span>
								<div className="space-y-1">
									<h1 className="text-xl font-semibold tracking-[-0.02em] text-ink">{m.dropFilesHere()}</h1>
									<p className="text-[13px] text-muted-ink">{m.orClickToBrowse()}</p>
								</div>
							</div>
						</motion.button>
					) : (
						<motion.div
							key={panel}
							initial={{ opacity: 0, y: 6 }}
							animate={{ opacity: 1, y: 0 }}
							exit={{ opacity: 0, y: -6 }}
							transition={{ duration: 0.18, ease: 'easeOut' }}
							// Same footprint as the drop zone so the composition stays anchored.
							className="flex min-h-[220px] w-full flex-col justify-center border border-line bg-paper px-7 shadow-hard">
							{panel === 'record' ? <RecordPanel /> : <LinkPanel />}
						</motion.div>
					)}
				</AnimatePresence>
			</div>

			<QuietRow />
		</div>
	)
}
