import { Bot, ChevronRight } from 'lucide-react'
import { m } from '~/paraglide/messages.js'
import LanguageInput from '~/components/language-input'
import { Button } from '~/components/ui/button'
import { Dialog, DialogContent, DialogHeader, DialogTitle } from '~/components/ui/dialog'
import { Switch } from '~/components/ui/switch'
import { openSettingsSection } from '~/lib/app'
import { useModelGates } from '~/providers/model-gates'
import { getFriendlyModelName } from '~/lib/model'
import { usePreferenceProvider } from '~/providers/preference'

function OptionRow({ label, checked, onChange }: { label: string; checked: boolean; onChange: (value: boolean) => void }) {
	return (
		<div className="flex items-center justify-between gap-4 py-2">
			<span className="text-sm text-ink">{label}</span>
			<Switch checked={checked} onCheckedChange={onChange} />
		</div>
	)
}

/**
 * Re-running a transcript is rarely "the same again" — it is usually the same audio with a different
 * language or model. The dialog surfaces those choices before the run starts.
 */
export default function RetranscribeDialog({
	open,
	onOpenChange,
	name,
	onConfirm,
}: {
	open: boolean
	onOpenChange: (open: boolean) => void
	name: string
	onConfirm: () => void
}) {
	const preference = usePreferenceProvider()
	// Same gate as the options popover: the models are fetched before either switch takes effect.
	const modelGates = useModelGates()
	// Renamed models keep their custom label; otherwise fall back to the file's friendly name.
	const modelPath = preference.modelPath
	const modelName = modelPath ? (preference.modelDisplayNames[modelPath] ?? getFriendlyModelName(modelPath.split(/[/\\]/).pop() ?? '')) : m.selectModel()

	return (
		<Dialog open={open} onOpenChange={onOpenChange}>
			<DialogContent className="max-w-md rounded-none border-line bg-paper p-6 text-ink shadow-hard">
				<DialogHeader>
					<DialogTitle className="text-lg font-semibold tracking-tight text-ink">{m.reTranscribe()}</DialogTitle>
				</DialogHeader>

				<p className="-mt-1 truncate font-mono text-[10px] tracking-[0.08em] text-muted-ink" title={name}>
					{name}
				</p>

				<div className="space-y-3 pt-2">
					<LanguageInput />

					<div className="divide-y divide-line rounded-none border border-line bg-paper px-3">
						<OptionRow
							label={m.recognizeSpeakers()}
							checked={preference.diarizeEnabled}
							onChange={(value) => void modelGates.toggleDiarization(value)}
						/>
						<OptionRow
							label={m.stableTimestamps()}
							checked={preference.stableTimestampsEnabled}
							onChange={(value) => void modelGates.toggleStableTimestamps(value)}
						/>
					</div>

					<button
						type="button"
						onClick={() => {
							onOpenChange(false)
							openSettingsSection('models')
						}}
						className="flex w-full cursor-pointer items-center justify-between gap-3 rounded-none border border-line bg-paper px-3 py-2.5 text-start text-ink shadow-hard-sm transition-colors duration-150 hover:bg-metal focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-signal">
						<span className="flex min-w-0 items-center gap-2">
							<Bot className="h-4 w-4 shrink-0 text-muted-ink" />
							<span className="min-w-0">
								<span className="block text-sm text-ink">{m.selectModel()}</span>
								<span className="block truncate font-mono text-[10px] tracking-[0.08em] text-muted-ink">{modelName}</span>
							</span>
						</span>
						<ChevronRight className="h-4 w-4 shrink-0 text-muted-ink" />
					</button>

					<div className="flex justify-end gap-2 pt-1">
						<Button
							variant="ghost"
							onClick={() => onOpenChange(false)}
							className="rounded-none border border-line bg-paper text-ink hover:bg-metal">
							{m.cancel()}
						</Button>
						<Button
							className="rounded-none bg-signal text-on-signal shadow-hard-sm hover:bg-signal/90 hover:text-on-signal"
							onClick={() => {
								onOpenChange(false)
								onConfirm()
							}}>
							{m.reTranscribe()}
						</Button>
					</div>
				</div>
			</DialogContent>
		</Dialog>
	)
}
