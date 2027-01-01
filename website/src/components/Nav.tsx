import { m } from '../paraglide/messages.js'
import { Link, useLocation, useNavigate } from 'react-router-dom'
import { Button } from '~/components/ui/button'
import Logo from '~/icons/Logo'
import type { Locale } from '../paraglide/runtime.js'
import LanguageSelector from './LanguageSelector'
import { requestDownloadWhenReady } from '~/lib/download-intent'
import { Moon, Sun } from 'lucide-react'

interface NavProps {
	locale: Locale
	availableLocales: readonly Locale[]
	onLocaleChange: (locale: Locale) => void
}

export default function Nav({ locale, availableLocales, onLocaleChange }: NavProps) {
	const navigate = useNavigate()
	const location = useLocation()

	function onDownloadClick(event: React.MouseEvent<HTMLAnchorElement>) {
		event.preventDefault()
		if (location.pathname !== '/') navigate('/')
		requestDownloadWhenReady()
	}

	return (
		<header className="sticky top-0 z-50 border-b border-line bg-paper text-ink shadow-hard-sm">
			<div className="site-container flex h-16 items-center gap-6">
				<Link
					to="/"
					className="flex items-center gap-2.5 rounded-none py-2 text-ink transition-opacity hover:opacity-80 focus-visible:ring-[3px] focus-visible:ring-ring focus-visible:outline-none">
					<Logo className="size-7" />
					<span className="text-[17px] font-semibold tracking-[-0.03em]">Vibe</span>
					<span className="sr-only">{m.home()}</span>
				</Link>

				<nav className="hidden items-center gap-1 sm:flex">
					<Link
						to="/features"
						className="inline-flex min-h-11 items-center rounded-none px-3 py-1.5 font-mono text-[11px] tracking-[0.08em] text-muted-ink uppercase transition-colors hover:bg-metal hover:text-ink focus-visible:ring-[3px] focus-visible:ring-ring focus-visible:outline-none">
						{m.features()}
					</Link>
					<Link
						to="/models"
						className="inline-flex min-h-11 items-center rounded-none px-3 py-1.5 font-mono text-[11px] tracking-[0.08em] text-muted-ink uppercase transition-colors hover:bg-metal hover:text-ink focus-visible:ring-[3px] focus-visible:ring-ring focus-visible:outline-none">
						{m.models()}
					</Link>
				</nav>

				<div className="ms-auto flex items-center gap-3">
					{import.meta.env.DEV && (
						<button
							type="button"
							aria-label="Toggle theme (dev)"
							onClick={() => document.documentElement.classList.toggle('dark')}
							className="inline-flex size-11 cursor-pointer items-center justify-center rounded-none border border-transparent text-muted-ink transition-colors hover:border-line hover:bg-metal hover:text-ink focus-visible:ring-[3px] focus-visible:ring-ring focus-visible:outline-none">
							<Sun className="size-4 dark:hidden" />
							<Moon className="hidden size-4 dark:block" />
						</button>
					)}
					<LanguageSelector locale={locale} availableLocales={availableLocales} onLocaleChange={onLocaleChange} />
					<div>
						<Button size="sm" asChild className="h-11 border-ink bg-signal px-4 text-on-signal shadow-hard-sm hover:bg-signal/90">
							<a href="#download" onClick={onDownloadClick}>
								{m.download()}
							</a>
						</Button>
					</div>
				</div>
			</div>
		</header>
	)
}
