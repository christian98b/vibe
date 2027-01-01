import { m } from '../paraglide/messages.js'
import { Link } from 'react-router-dom'
import Discord from '~/icons/Discord'
import Github from '~/icons/Github'
import Logo from '~/icons/Logo'

interface FooterProps {
	onOpenKofi: () => void
	onOpenPrivacyPolicy: () => void
}

const linkClass =
	'rounded-none text-start text-sm text-muted-ink underline decoration-transparent underline-offset-4 transition-colors hover:text-ink hover:decoration-line focus-visible:ring-[3px] focus-visible:ring-ring focus-visible:outline-none max-sm:inline-flex max-sm:min-h-11 max-sm:min-w-11 max-sm:items-center'
const iconClass =
	'inline-flex size-11 items-center justify-center rounded-none border border-line bg-paper text-ink shadow-hard-sm transition-[box-shadow,background-color] duration-150 hover:bg-signal hover:text-on-signal focus-visible:ring-[3px] focus-visible:ring-ring focus-visible:outline-none'

export default function Footer({ onOpenKofi, onOpenPrivacyPolicy }: FooterProps) {
	return (
		<footer className="mt-24 border-t border-line bg-metal text-ink">
			<div className="site-container flex flex-col gap-10 py-12 md:flex-row md:items-start md:justify-between md:gap-16">
				{/* Brand + tagline + social */}
				<div className="flex flex-col items-start gap-4">
					<Link
						to="/"
						className="flex items-center gap-2.5 rounded-none py-2.5 text-ink transition-opacity hover:opacity-80 focus-visible:ring-[3px] focus-visible:ring-ring focus-visible:outline-none">
						<Logo className="size-6" />
						<span className="text-[15px] font-semibold tracking-[-0.03em]">Vibe</span>
					</Link>
					<p className="max-w-[36ch] text-start text-sm text-muted-ink">{m.title()}</p>
					<div className="flex items-center gap-2">
						<a className={iconClass} href="https://github.com/christian98b/vibe" target="_blank" rel="noreferrer" aria-label="GitHub">
							<Github width="16" height="16" />
						</a>
						<a className={iconClass} href="https://discord.gg/EcxWSstQN8" target="_blank" rel="noreferrer" aria-label="Discord">
							<Discord className="size-4" />
						</a>
					</div>
					<p className="mt-2 font-mono text-[11px] tracking-[0.08em] text-muted-ink" dir="ltr">
						© {new Date().getFullYear()} Vibe
					</p>
				</div>

				{/* Link columns */}
				<nav className="flex flex-wrap gap-x-10 gap-y-4 md:gap-x-16">
					<div className="flex flex-col items-start gap-3">
						<Link className={linkClass} to="/">
							{m.home()}
						</Link>
						<Link className={linkClass} to="/features">
							{m.features()}
						</Link>
						<Link className={linkClass} to="/models">
							{m.models()}
						</Link>
						<Link className={linkClass} to="/docs">
							{m.documentation()}
						</Link>
						<Link className={linkClass} to="/changelog">
							{m.changelog()}
						</Link>
					</div>
					<div className="flex flex-col items-start gap-3">
						<button className={linkClass} onClick={onOpenKofi}>
							{m['support-vibe']()}
						</button>
						<button className={linkClass} onClick={onOpenPrivacyPolicy}>
							{m['privacy-policy']()}
						</button>
						<a className={linkClass} href="https://github.com/christian98b/vibe" target="_blank" rel="noreferrer">
							GitHub
						</a>
					</div>
				</nav>
			</div>
		</footer>
	)
}
