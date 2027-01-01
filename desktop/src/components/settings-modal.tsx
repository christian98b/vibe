import { useEffect, useRef } from 'react'
import { m } from '~/paraglide/messages.js'
import { ModifyState } from '~/lib/types'
import SettingsPage from '~/pages/settings/page'

interface SettingsModalProps {
	visible: boolean
	setVisible: ModifyState<boolean>
	scrollTo?: string
}

export default function SettingsModal({ visible, setVisible, scrollTo }: SettingsModalProps) {
	const dialogRef = useRef<HTMLDivElement>(null)

	useEffect(() => {
		if (!visible) return

		const prevBodyOverflow = document.body.style.overflow
		const prevHtmlOverflow = document.documentElement.style.overflow
		document.body.style.overflow = 'hidden'
		document.documentElement.style.overflow = 'hidden'

		return () => {
			document.body.style.overflow = prevBodyOverflow
			document.documentElement.style.overflow = prevHtmlOverflow
		}
	}, [visible])

	useEffect(() => {
		if (!visible) return
		const previousFocus = document.activeElement as HTMLElement | null
		const dialog = dialogRef.current
		const focusable = () =>
			Array.from(
				dialog?.querySelectorAll<HTMLElement>(
					'button:not([disabled]), [href], input:not([disabled]), select:not([disabled]), textarea:not([disabled]), [tabindex]:not([tabindex="-1"])',
				) ?? [],
			).filter((element) => element.getClientRects().length > 0)

		focusable()[0]?.focus()

		function onKeyDown(event: KeyboardEvent) {
			if (event.defaultPrevented) return
			if (event.key === 'Escape') {
				event.preventDefault()
				setVisible(false)
				return
			}
			if (event.key !== 'Tab' || !dialog) return
			const items = focusable()
			if (items.length === 0) {
				event.preventDefault()
				dialog.focus()
				return
			}
			const first = items[0]!
			const last = items[items.length - 1]!
			if (!dialog.contains(document.activeElement)) {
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
	}, [visible, setVisible])

	if (!visible) return null

	return (
		<div className="fixed inset-0 z-50 overflow-hidden bg-black/45" onMouseDown={() => setVisible(false)}>
			<div
				ref={dialogRef}
				role="dialog"
				aria-modal="true"
				aria-label={m.settings()}
				tabIndex={-1}
				className="h-full overflow-y-auto overscroll-contain"
				onMouseDown={() => setVisible(false)}>
				<SettingsPage setVisible={setVisible} scrollTo={scrollTo} />
			</div>
		</div>
	)
}
