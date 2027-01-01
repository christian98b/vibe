import { Share, Plus, X, Smartphone } from 'lucide-react'

import { Button } from '~/components/ui/button'
import { useInstall } from '~/lib/use-install'

interface Props {
	/**
	 * `pre-pairing` is shown in the unpaired empty state and argues for
	 * installing *first*: on iOS the installed app gets its own storage, so a
	 * pairing scanned in Safari does not follow you into the installed app.
	 */
	variant: 'pre-pairing' | 'subtle'
}

export function InstallHint({ variant }: Props) {
	const { mode, install, dismiss } = useInstall()
	if (mode === 'none') return null

	const prePairing = variant === 'pre-pairing'

	return (
		<div
			className={
				prePairing ? 'rounded-none border border-line bg-metal p-4 shadow-hard' : 'mt-2 rounded-none border border-line bg-paper p-4 shadow-hard-sm'
			}>
			<div className="flex items-start gap-3">
				<Smartphone className="mt-0.5 size-5 shrink-0 text-ink" />
				<div className="min-w-0 flex-1">
					<p className="text-base font-bold tracking-tight text-ink">Add Vibe Phone to your home screen</p>

					{mode === 'ios-manual' ? (
						<p className="mt-2 flex flex-wrap items-center gap-1 text-xs leading-relaxed text-muted-ink">
							Tap <Share className="inline size-3.5" /> Share, then <Plus className="inline size-3.5" /> Add to Home Screen.
						</p>
					) : null}

					<p className="mt-2 text-sm leading-relaxed text-muted-ink">
						{prePairing
							? 'Install first, then scan the QR code from inside the installed app — on iOS the installed app keeps its own storage, so a pairing made in the browser does not carry over.'
							: 'It opens full screen, and keeps your pairing from being cleared when the browser tidies up unused sites.'}
					</p>

					{mode === 'prompt' && (
						<Button size="sm" className="mt-3 h-11" onClick={() => void install()}>
							Add to home screen
						</Button>
					)}
				</div>
				<button
					type="button"
					onClick={dismiss}
					aria-label="Dismiss"
					className="-me-2 -mt-2 flex size-11 shrink-0 cursor-pointer items-center justify-center rounded-none text-muted-ink transition-colors duration-150 hover:bg-accent hover:text-ink focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring">
					<X className="size-4" />
				</button>
			</div>
		</div>
	)
}
