import { useEffect, useRef, type ReactNode } from 'react'
import { Link2Off, X } from 'lucide-react'

import { Button } from '~/components/ui/button'
import { LanguagePicker } from '~/components/language-picker'
import { truncateId, type Capabilities } from '~/lib/handoff'

/**
 * Desktop settings grouping with FORM square surfaces: mono group labels over
 * one Line-bordered container of full-width, touch-sized rows.
 */
function SettingsGroup({ title, children }: { title?: ReactNode; children: ReactNode }) {
	return (
		<section className="space-y-2">
			{title && <h3 className="eyebrow px-1">{title}</h3>}
			<div className="divide-y divide-line overflow-hidden rounded-none border border-line bg-paper shadow-hard-sm">{children}</div>
		</section>
	)
}

function SettingsRow({ label, children }: { label: ReactNode; children?: ReactNode }) {
	return (
		<div className="flex min-h-[52px] items-center justify-between gap-4 px-4 py-2.5">
			<div className="shrink-0 text-sm font-medium text-ink">{label}</div>
			{children && <div className="flex min-w-0 items-center justify-end gap-1.5 text-end">{children}</div>}
		</div>
	)
}

interface Props {
	open: boolean
	endpointId: string
	capabilities: Capabilities | null
	lang: string
	onLangChange: (lang: string) => void
	onUnpair: () => void
	onClose: () => void
}

export function SettingsSheet({ open, endpointId, capabilities, lang, onLangChange, onUnpair, onClose }: Props) {
	const sheetRef = useRef<HTMLDivElement>(null)
	const onCloseRef = useRef(onClose)

	useEffect(() => {
		onCloseRef.current = onClose
	}, [onClose])

	useEffect(() => {
		if (!open) return
		const previousFocus = document.activeElement as HTMLElement | null
		const sheet = sheetRef.current
		const focusable = () =>
			Array.from(
				sheet?.querySelectorAll<HTMLElement>(
					'button:not([disabled]), [href], input:not([disabled]), select:not([disabled]), textarea:not([disabled]), [tabindex]:not([tabindex="-1"])',
				) ?? [],
			).filter((element) => element.getClientRects().length > 0)

		focusable()[0]?.focus()

		function onKeyDown(event: KeyboardEvent) {
			if (event.defaultPrevented) return
			if (event.key === 'Escape') {
				// An open popover gets the first Escape; the next one closes the sheet.
				if (document.querySelector('[data-radix-popper-content-wrapper] [data-state="open"]')) return
				event.preventDefault()
				onCloseRef.current()
				return
			}
			if (event.key !== 'Tab' || !sheet) return
			const items = focusable()
			if (items.length === 0) {
				event.preventDefault()
				sheet.focus()
				return
			}
			const first = items[0]!
			const last = items[items.length - 1]!
			if (!sheet.contains(document.activeElement)) {
				event.preventDefault()
				;(event.shiftKey ? last : first).focus()
				return
			}
			if (event.shiftKey && document.activeElement === first) {
				event.preventDefault()
				last.focus()
			} else if (!event.shiftKey && document.activeElement === last) {
				event.preventDefault()
				first.focus()
			}
		}

		document.addEventListener('keydown', onKeyDown)
		return () => {
			document.removeEventListener('keydown', onKeyDown)
			previousFocus?.focus()
		}
	}, [open])

	if (!open) return null

	// Every option below comes from the desktop's capabilities reply.
	const canAuto = capabilities?.languageDetection ?? false
	const hasLanguages = (capabilities?.languages.length ?? 0) > 0

	return (
		<div className="fixed inset-0 z-50 flex items-end bg-black/50" onClick={onClose}>
			<div
				ref={sheetRef}
				role="dialog"
				aria-modal="true"
				aria-labelledby="settings-sheet-title"
				tabIndex={-1}
				className="animate-in-smooth safe-bottom max-h-[85dvh] w-full overflow-y-auto rounded-none border border-line bg-paper px-5 pt-5 shadow-hard"
				onClick={(e) => e.stopPropagation()}>
				<div className="mb-5 flex items-center justify-between border-b border-line pb-4">
					<h2 id="settings-sheet-title" className="text-2xl font-bold tracking-tight text-ink">
						Settings
					</h2>
					<Button variant="outline" size="icon" className="size-11" onClick={onClose} aria-label="Close settings">
						<X />
					</Button>
				</div>

				{/* Grouped rows keep the desktop's 52px minimum touch target inside square FORM containers. */}
				<div className="mb-6 space-y-6">
					<SettingsGroup title="Desktop">
						<SettingsRow label="Paired with">
							<code className="font-mono text-xs text-muted-ink">{truncateId(endpointId)}</code>
						</SettingsRow>
						{capabilities?.modelName && (
							<SettingsRow label="Model">
								<code className="font-mono text-xs break-all text-muted-ink">{capabilities.modelName}</code>
							</SettingsRow>
						)}
					</SettingsGroup>

					<SettingsGroup title="Language">
						{!hasLanguages ? (
							<p className="px-4 py-3 text-xs leading-relaxed text-muted-ink">
								The desktop has not reported any languages yet. Load a model in Vibe, then re-check.
							</p>
						) : (
							<div className="space-y-3 px-4 py-4">
								<LanguagePicker capabilities={capabilities} value={lang} onChange={onLangChange} />
								<p className="text-xs leading-relaxed text-muted-ink">
									{canAuto
										? 'Auto-detect lets the model work out the spoken language.'
										: 'This model cannot detect the language, so pick one explicitly.'}
								</p>
							</div>
						)}
					</SettingsGroup>
				</div>

				<Button variant="destructive" className="h-12 w-full shadow-hard" onClick={onUnpair}>
					<Link2Off />
					Unpair this phone
				</Button>
			</div>
		</div>
	)
}
