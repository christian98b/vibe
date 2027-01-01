import { useState } from 'react'
import { AlertTriangle, Check, Copy, HardDriveDownload, Mic, QrCode, RefreshCw, RotateCcw, Settings, Square, Trash2 } from 'lucide-react'

import { InstallHint } from '~/components/install-hint'
import { OutboxCard } from '~/components/outbox-card'
import { SettingsSheet } from '~/components/settings-sheet'
import { VibeMark } from '~/components/vibe-mark'
import { Badge } from '~/components/ui/badge'
import { Button } from '~/components/ui/button'
import { Card, CardContent } from '~/components/ui/card'
import { Progress } from '~/components/ui/progress'
import { Spinner } from '~/components/ui/spinner'
import { basename, truncateId } from '~/lib/handoff'
import { languageLabel } from '~/lib/languages'
import { formatDuration, formatSize } from '~/lib/recorder'
import { cn } from '~/lib/style'
import { useHandoffSession } from '~/lib/use-handoff-session'

export function App() {
	// Everything below is markup: the state machine lives in the hook.
	const {
		secure,
		recordable,
		peer,
		capabilities,
		capabilitiesError,
		capabilitiesLoading,
		refreshCapabilities,
		phase,
		elapsed,
		status,
		uploadPct,
		transcribePct,
		loadingModel,
		sizeWarning,
		transcript,
		savedPath,
		failure,
		activeId,
		hasRecording,
		startRecording,
		stopRecording,
		outbox,
		persisted,
		pumpOutbox,
		discardQueued,
		lang,
		onLangChange,
		copied,
		onCopy,
		onDiscard,
		onUnpair,
	} = useHandoffSession()

	const [settingsOpen, setSettingsOpen] = useState(false)

	const unpair = () => {
		setSettingsOpen(false)
		onUnpair()
	}

	if (!secure) return <Shell>{<InsecureNotice />}</Shell>
	if (!peer) return <Shell>{<UnpairedNotice />}</Shell>

	const recording = phase === 'recording'
	const busy = phase === 'sending'

	// Recording is gated on the desktop being ready, and on having a language
	// when the loaded model cannot detect one for itself.
	const modelLoaded = capabilities?.modelLoaded ?? false
	const maxBytes = capabilities?.maxAudioBytes ?? 0
	const needsExplicitLang = !!capabilities && !capabilities.languageDetection && !lang
	const ready = recordable && modelLoaded && !needsExplicitLang
	const langSummary = lang ? languageLabel(lang) : 'Auto-detect'

	return (
		<Shell
			onSettings={() => setSettingsOpen(true)}
			badge={
				<Badge variant="secondary" className="font-mono text-[10px] font-normal">
					{truncateId(peer.endpointId)}
				</Badge>
			}>
			{!recordable && (
				<Card className="mb-4 border-destructive bg-paper shadow-hard-sm">
					<CardContent className="p-5 text-sm leading-relaxed text-muted-ink">
						This browser has no <code className="font-mono">MediaRecorder</code>, so it cannot record audio. Use Safari 17+ or Chrome.
					</CardContent>
				</Card>
			)}

			{capabilitiesLoading && (
				<Card className="stagger-in mb-4 border-line bg-paper shadow-hard">
					<CardContent className="flex items-center gap-3 p-5 text-sm leading-relaxed text-muted-ink">
						<Spinner className="size-4" />
						<span>Asking your desktop what it can do…</span>
					</CardContent>
				</Card>
			)}

			{!capabilitiesLoading && capabilitiesError && (
				<Card className="stagger-in mb-4 border-destructive bg-paper shadow-hard">
					<CardContent className="space-y-3 p-5">
						<div className="flex items-center gap-2 text-destructive">
							<AlertTriangle className="size-4" />
							<span className="eyebrow text-destructive">{capabilitiesError.code}</span>
						</div>
						<p className="text-sm">{capabilitiesError.message}</p>
						{capabilitiesError.code === 'unauthorized' ? (
							<>
								<p className="text-sm leading-relaxed text-muted-ink">
									This pairing is no longer valid — the desktop has a new token. Unpair and scan the QR code again.
								</p>
								<Button variant="destructive" className="h-12 w-full" onClick={unpair}>
									Unpair and rescan
								</Button>
							</>
						) : (
							<Button className="h-12 w-full" onClick={() => void refreshCapabilities(peer)}>
								<RefreshCw />
								Try again
							</Button>
						)}
					</CardContent>
				</Card>
			)}

			{!capabilitiesLoading && capabilities && !capabilities.modelLoaded && (
				<Card className="stagger-in mb-4 border-line bg-paper shadow-hard">
					<CardContent className="space-y-3 p-5">
						<h2 className="text-xl font-bold tracking-tight text-ink">No model loaded</h2>
						<p className="text-sm leading-relaxed text-muted-ink">
							Load a model in Vibe on your desktop, then re-check. Recording is disabled until then.
						</p>
						<Button className="h-12 w-full" onClick={() => void refreshCapabilities(peer)}>
							<RefreshCw />
							Re-check
						</Button>
					</CardContent>
				</Card>
			)}

			{needsExplicitLang && (
				<Card className="stagger-in mb-4 border-line bg-paper shadow-hard">
					<CardContent className="space-y-3 p-5">
						<p className="text-sm leading-relaxed text-muted-ink">This model cannot detect the spoken language. Choose one before recording.</p>
						<Button className="h-12 w-full" onClick={() => setSettingsOpen(true)}>
							Choose a language
						</Button>
					</CardContent>
				</Card>
			)}

			<OutboxCard entries={outbox} activeId={activeId} busy={busy} persisted={persisted} onSendNow={() => void pumpOutbox()} onDelete={discardQueued} />

			<Card className="mb-4 border-line bg-metal shadow-hard">
				<CardContent className="flex flex-col items-center px-5 py-8">
					<button
						type="button"
						disabled={!ready || busy}
						onClick={recording ? stopRecording : () => void startRecording()}
						aria-label={recording ? 'Stop recording' : 'Start recording'}
						className={cn(
							'flex size-44 cursor-pointer flex-col items-center justify-center gap-3 rounded-full border-2 text-lg font-bold shadow-hard transition-transform duration-150 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring focus-visible:ring-offset-4 focus-visible:ring-offset-metal active:scale-[0.97] disabled:cursor-not-allowed disabled:opacity-50',
							recording ? 'record-pulse border-recording bg-recording text-recording-foreground' : 'border-ink bg-signal text-on-signal',
						)}>
						{recording ? <Square className="size-9 fill-current" /> : <Mic className="size-10" />}
						<span>{recording ? 'Stop' : 'Record'}</span>
					</button>

					<div className="mt-6 flex min-h-10 items-center font-mono text-4xl font-semibold tracking-tight text-ink tabular-nums">
						{recording ? formatDuration(elapsed) : ''}
					</div>
					{recording && sizeWarning && maxBytes > 0 && (
						<p className="mt-2 max-w-xs border border-line bg-paper px-3 py-2 text-center text-xs leading-relaxed text-destructive">
							Approaching your desktop's {formatSize(maxBytes)} limit — recording will stop there.
						</p>
					)}
					<p className="mt-2 text-center text-sm leading-relaxed text-muted-ink">
						{recording ? 'Keep this screen open.' : 'Tap to record, tap again to send.'}
					</p>

					{capabilities?.modelLoaded && (
						<p className="mt-4 border-t border-line pt-3 text-center text-xs leading-relaxed text-muted-ink">
							{langSummary}
							{capabilities.modelName && (
								<>
									{' · '}
									<code className="font-mono text-[11px] text-ink">{capabilities.modelName}</code>
								</>
							)}
						</p>
					)}
				</CardContent>
			</Card>

			{(busy || status || uploadPct !== null || failure) && (
				<Card className="stagger-in mb-4 border-line bg-paper shadow-hard">
					<CardContent className="space-y-4 p-5">
						{status && (
							<div className="flex items-center gap-3 border-b border-line pb-4 text-sm font-medium text-ink">
								{busy ? <Spinner className="size-4 shrink-0" /> : <span aria-hidden className="size-2.5 shrink-0 rounded-full bg-signal" />}
								<span>{status}</span>
							</div>
						)}

						{busy && <p className="text-xs text-muted-ink">Keep this screen open until the transcript arrives.</p>}

						{uploadPct !== null && <Meter label="Upload" value={uploadPct} />}
						{loadingModel && <IndeterminateMeter label="Loading model" />}
						{transcribePct !== null && <Meter label="Transcribing" value={transcribePct} />}

						{failure && (
							<div className="rounded-none border border-destructive bg-paper p-4 shadow-hard-sm">
								<div className="mb-1 flex items-center gap-2 text-destructive">
									<AlertTriangle className="size-4" />
									<span className="eyebrow text-destructive">{failure.code}</span>
								</div>
								<p className="text-sm">{failure.message}</p>
							</div>
						)}

						{phase === 'done' && savedPath && (
							<div className="flex items-start gap-2 rounded-none border border-line bg-metal p-3 text-xs leading-relaxed text-muted-ink">
								<HardDriveDownload className="mt-0.5 size-3.5 shrink-0" />
								<span>
									Saved on your desktop as <code className="font-mono break-all">{basename(savedPath)}</code>
								</span>
							</div>
						)}

						{(failure || phase === 'done') && (
							<div className="flex flex-wrap gap-3">
								{failure && hasRecording && (
									<Button className="h-12 flex-1" onClick={() => void pumpOutbox()}>
										<RotateCcw />
										Retry send
									</Button>
								)}
								<Button variant="outline" className="h-12 flex-1" onClick={onDiscard}>
									<Trash2 />
									Discard
								</Button>
							</div>
						)}
					</CardContent>
				</Card>
			)}

			{transcript && (
				<Card className="stagger-in mb-4 border-line bg-paper shadow-hard">
					<CardContent className="p-5">
						<div className="mb-4 flex items-center justify-between border-b border-line pb-3">
							<span className="eyebrow">Transcript</span>
							<Button variant="outline" size="sm" className="h-11" onClick={() => void onCopy()}>
								{copied ? <Check /> : <Copy />}
								{copied ? 'Copied' : 'Copy'}
							</Button>
						</div>
						<p className="whitespace-pre-wrap break-words text-base leading-7 text-ink">{transcript}</p>
					</CardContent>
				</Card>
			)}

			<InstallHint variant="subtle" />

			<SettingsSheet
				open={settingsOpen}
				endpointId={peer.endpointId}
				capabilities={capabilities}
				lang={lang}
				onLangChange={onLangChange}
				onUnpair={unpair}
				onClose={() => setSettingsOpen(false)}
			/>
		</Shell>
	)
}

function Meter({ label, value }: { label: string; value: number }) {
	return (
		<div className="space-y-2">
			<div className="flex items-center justify-between gap-3">
				<span className="eyebrow">{label}</span>
				<span className="font-mono text-[10px] tracking-[0.08em] text-ink tabular-nums">{value}%</span>
			</div>
			<Progress value={value} className="progress-signal h-2" />
		</div>
	)
}

/** For work with no reportable percentage — the desktop loading a model. */
function IndeterminateMeter({ label }: { label: string }) {
	return (
		<div className="space-y-2">
			<div className="flex items-center justify-between gap-3">
				<span className="eyebrow">{label}</span>
				<span className="text-[11px] text-muted-ink">this can take a while</span>
			</div>
			<div className="relative h-2 w-full overflow-hidden rounded-none border border-line bg-metal">
				<div className="signal-sheen" />
			</div>
		</div>
	)
}

function Shell({ children, onSettings, badge }: { children: React.ReactNode; onSettings?: () => void; badge?: React.ReactNode }) {
	return (
		<div className="safe-bottom mx-auto flex min-h-dvh w-full max-w-md flex-col px-4">
			<header className="safe-top flex items-start justify-between gap-3 border-b border-line pb-4">
				<div className="flex min-w-0 items-center gap-3">
					<div className="flex size-11 shrink-0 items-center justify-center rounded-none border border-line bg-metal shadow-hard-sm">
						<VibeMark className="size-6" />
					</div>
					<div className="min-w-0">
						<h1 className="text-2xl font-bold leading-none tracking-tight text-ink">
							Vibe <span className="font-medium text-muted-ink">Phone</span>
						</h1>
						{badge && <div className="mt-2">{badge}</div>}
					</div>
				</div>
				{onSettings && (
					<Button variant="outline" size="icon" className="size-11 shrink-0" onClick={onSettings} aria-label="Settings">
						<Settings />
					</Button>
				)}
			</header>
			<main className="flex-1 py-5">{children}</main>
		</div>
	)
}

function UnpairedNotice() {
	return (
		<div className="space-y-4">
			<Card className="stagger-in border-line bg-paper shadow-hard">
				<CardContent className="flex flex-col items-center gap-5 px-6 py-10 text-center">
					<div className="flex size-20 items-center justify-center rounded-none border border-line bg-metal text-ink shadow-hard">
						<QrCode className="size-9" />
					</div>
					<div>
						<h2 className="text-2xl font-bold tracking-tight text-ink">Not paired yet</h2>
						<p className="mt-2 text-sm leading-relaxed text-muted-ink">
							Scan the QR code in Vibe &rarr; Settings &rarr; Phone to link this device to your desktop.
						</p>
						<p className="mt-4 text-xs leading-relaxed text-muted-ink">
							Paired before and seeing this? Scanning the QR code again is all it takes — it re-pairs in one step.
						</p>
					</div>
				</CardContent>
			</Card>
			<InstallHint variant="pre-pairing" />
		</div>
	)
}

function InsecureNotice() {
	return (
		<Card className="stagger-in border-destructive bg-paper shadow-hard">
			<CardContent className="flex flex-col gap-4 p-6">
				<div className="flex items-center gap-2 text-destructive">
					<AlertTriangle className="size-5" />
					<h2 className="text-xl font-bold tracking-tight text-ink">Insecure connection</h2>
				</div>
				<p className="text-sm leading-relaxed text-muted-ink">
					Microphone access needs HTTPS or <code className="font-mono">localhost</code>. This page was served over plain HTTP from{' '}
					<code className="font-mono break-all">{location.origin}</code>, so recording is disabled.
				</p>
				<p className="text-sm leading-relaxed text-muted-ink">
					Open it on the desktop at <code className="font-mono">http://localhost:8088</code>, or put the app behind HTTPS (or a tunnel) before testing
					on a phone.
				</p>
			</CardContent>
		</Card>
	)
}
