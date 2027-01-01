import { m } from '../paraglide/messages.js'
import { Dialog, DialogContent } from '~/components/ui/dialog'
import SupportButton from './SupportButton'

interface PostDownloadProps {
	open: boolean
	onOpenChange: (open: boolean) => void
	onOpenKofi: () => void
}

const steps = [m['post-download-step-open-installer'], m['post-download-step-follow-prompts'], m['post-download-step-launch']]

export default function PostDownload({ open, onOpenChange, onOpenKofi }: PostDownloadProps) {
	return (
		<Dialog open={open} onOpenChange={onOpenChange}>
			<DialogContent className="w-[92vw] max-w-md rounded-none border-line bg-paper p-7 text-ink shadow-hard">
				<div className="flex flex-col gap-2">
					<p className="eyebrow text-muted-ink">{m.download()}</p>
					<h3 className="text-xl font-semibold tracking-[-0.02em] text-ink">{m['your-download-is-starting']()}</h3>
					<p className="text-[13px] leading-6 text-muted-ink">{m['download-starting-description']()}</p>
				</div>

				<ol className="mt-6 flex flex-col divide-y divide-line border-y border-line">
					{steps.map((step, index) => (
						<li key={index} className="flex items-center gap-3 py-3">
							<span className="flex size-6 shrink-0 items-center justify-center rounded-none border border-line bg-metal font-mono text-[11px] font-medium text-ink">
								{index + 1}
							</span>
							<span className="text-[13px] leading-6 text-ink">{step()}</span>
						</li>
					))}
				</ol>

				<div className="mt-6 flex flex-col items-center gap-3">
					<p className="text-[13px] text-muted-ink">{m['support-while-you-wait']()}</p>
					<SupportButton onOpenKofi={onOpenKofi} />
				</div>
			</DialogContent>
		</Dialog>
	)
}
