import { useEffect, useRef, useState } from 'react'
import { Check, Languages } from 'lucide-react'
import { m } from '../paraglide/messages.js'
import type { Locale } from '../paraglide/runtime.js'

interface LanguageSelectorProps {
	locale: Locale
	availableLocales: readonly Locale[]
	onLocaleChange: (locale: Locale) => void
}

export default function LanguageSelector({ locale, availableLocales, onLocaleChange }: LanguageSelectorProps) {
	const [open, setOpen] = useState(false)
	const menuRef = useRef<HTMLDivElement>(null)
	const languageNames = new Intl.DisplayNames([locale], { type: 'language' })

	useEffect(() => {
		function closeOnOutsideClick(event: MouseEvent) {
			if (!menuRef.current?.contains(event.target as Node)) setOpen(false)
		}
		document.addEventListener('mousedown', closeOnOutsideClick)
		return () => document.removeEventListener('mousedown', closeOnOutsideClick)
	}, [])

	return (
		<div ref={menuRef} className="relative">
			<button
				type="button"
				aria-label={m.language()}
				aria-expanded={open}
				onClick={() => setOpen((value) => !value)}
				className="inline-flex h-11 min-w-11 items-center justify-center gap-1.5 rounded-none border border-transparent px-2 text-muted-ink transition-colors hover:border-line hover:bg-metal hover:text-ink focus-visible:ring-[3px] focus-visible:ring-ring focus-visible:outline-none">
				<Languages aria-hidden="true" className="size-4" />
			</button>
			{open && (
				<div className="absolute top-full end-0 z-50 mt-2 min-w-52 rounded-none border border-line bg-paper p-1.5 text-ink shadow-hard">
					{availableLocales.map((code) => (
						<button
							key={code}
							type="button"
							onClick={() => {
								onLocaleChange(code)
								setOpen(false)
							}}
							className={`flex min-h-11 w-full items-center justify-between gap-4 rounded-none px-3 py-2 text-start text-sm whitespace-nowrap transition-colors hover:bg-metal hover:text-ink focus-visible:ring-[3px] focus-visible:ring-ring focus-visible:outline-none ${
								code === locale ? 'text-ink' : 'text-muted-ink'
							}`}>
							<span>{languageNames.of(code) ?? code}</span>
							{code === locale && <Check aria-hidden="true" className="size-3.5 text-ink" />}
						</button>
					))}
				</div>
			)}
		</div>
	)
}
