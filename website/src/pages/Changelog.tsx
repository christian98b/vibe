import { useEffect, useState } from 'react'
import { Link, useParams } from 'react-router-dom'
import DOMPurify from 'dompurify'
import { cn } from '~/lib/style'
import { findRelease, hasTranslations, isNewer, loadReleases, releases, sections, type Release, type Section } from '~/lib/changelog'
import { m } from '~/paraglide/messages.js'
import { getLocale, getTextDirection, type Locale } from '~/paraglide/runtime.js'

const badge: Record<Section, string> = {
	New: 'border-ink bg-signal text-on-signal',
	Improved: 'border-line bg-metal text-ink',
	Fixed: 'border-line bg-paper text-ink',
}

const label: Record<Section, () => string> = {
	New: () => m.changelogNew(),
	Improved: () => m.changelogImproved(),
	Fixed: () => m.changelogFixed(),
}

const inline = [
	'[&_a]:underline [&_a]:decoration-line [&_a]:underline-offset-4 [&_a]:transition-colors hover:[&_a]:decoration-ink',
	'[&_strong]:font-medium [&_strong]:text-ink',
	'[&_code]:rounded-none [&_code]:border [&_code]:border-line [&_code]:bg-metal [&_code]:px-1.5 [&_code]:py-0.5 [&_code]:font-mono [&_code]:text-[13px] [&_code]:text-ink',
].join(' ')

/** One formatter per locale — building an Intl.DateTimeFormat is the expensive part, not using it. */
const formatters = new Map<string, Intl.DateTimeFormat>()

/** Written in the language the entry is written in, so "4 בספטמבר 2026" sits under Hebrew notes. */
function formatDate(date: string, locale: string) {
	let formatter = formatters.get(locale)
	if (!formatter) {
		formatter = new Intl.DateTimeFormat(locale, { year: 'numeric', month: 'long', day: 'numeric', timeZone: 'UTC' })
		formatters.set(locale, formatter)
	}
	return formatter.format(new Date(`${date}T00:00:00Z`))
}

/**
 * The version on the stable channel, read from the file the app itself updates from. A release
 * newer than it has only reached the beta channel, and stops being marked the moment it is promoted.
 */
function useStableVersion() {
	const [version, setVersion] = useState<string | null>(null)
	useEffect(() => {
		let alive = true
		fetch(`${import.meta.env.BASE_URL}updater/stable.json`)
			.then((response) => (response.ok ? response.json() : null))
			.then((channel) => {
				if (alive && typeof channel?.version === 'string') setVersion(channel.version)
			})
			.catch(() => {})
		return () => {
			alive = false
		}
	}, [])
	return version
}

function Entry({ release, single, beta }: { release: Release; single: boolean; beta: boolean }) {
	const id = `v${release.version}`
	return (
		<article
			id={id}
			className="grid scroll-mt-24 gap-4 rounded-none border border-line bg-paper p-5 text-ink shadow-hard-sm [contain-intrinsic-size:auto_28rem] [content-visibility:auto] sm:p-6 lg:grid-cols-[10rem_1fr] lg:gap-12"
			dir={getTextDirection(release.locale as Locale)}>
			{/* The version and date stay put while the entry's notes scroll past. */}
			<div className="lg:sticky lg:top-24 lg:self-start">
				<Link
					to={`/changelog/${release.version}`}
					className="rounded-none font-mono text-[13px] font-medium text-ink underline decoration-line underline-offset-4 transition-colors hover:decoration-ink focus-visible:ring-[3px] focus-visible:ring-ring focus-visible:outline-none">
					{id}
				</Link>
				{beta && (
					<span className="ms-2 inline-block rounded-none border border-line bg-metal px-2 py-0.5 align-middle font-mono text-[10px] font-medium tracking-[0.08em] text-ink uppercase">
						{m.changelogBeta()}
					</span>
				)}
				<time dateTime={release.date} className="mt-1 block text-[13px] text-muted-ink">
					{formatDate(release.date, release.locale)}
				</time>
				{beta && <p className="mt-2 max-w-[18rem] text-[12px] leading-5 text-muted-ink">{m.changelogBetaHint()}</p>}
				{single && (
					<Link
						to="/changelog"
						className="mt-4 block rounded-none text-[13px] text-muted-ink underline decoration-line underline-offset-4 hover:text-ink focus-visible:ring-[3px] focus-visible:ring-ring focus-visible:outline-none">
						{m.changelogAll()}
					</Link>
				)}
			</div>
			<div className="max-w-[68ch]">
				<h2 className="text-[1.75rem] leading-[1.1] font-semibold tracking-[-0.03em] text-ink">{release.title}</h2>
				{sections.map((section) => {
					const items = release.items.filter((item) => item.section === section)
					if (items.length === 0) return null
					return (
						<section key={section} className="mt-7">
							<span
								className={cn(
									'inline-block rounded-none border px-2.5 py-1 font-mono text-[10px] font-medium tracking-[0.08em] uppercase',
									badge[section],
								)}>
								{label[section]()}
							</span>
							<ul className="mt-3 list-disc space-y-2 ps-5 text-[15px] leading-7 text-muted-ink">
								{items.map((item, i) => (
									<li key={i} className={inline} dangerouslySetInnerHTML={{ __html: DOMPurify.sanitize(item.html) }} />
								))}
							</ul>
						</section>
					)
				})}
			</div>
		</article>
	)
}

export default function Changelog() {
	const { version } = useParams()
	const stable = useStableVersion()
	// A locale with translations waits for them instead of painting English first: swapping
	// English for, say, Hebrew a moment later flips direction and reflows the whole page.
	const [list, setList] = useState<Release[] | null>(() => (hasTranslations(getLocale()) ? null : releases))
	const one = version && list ? findRelease(version, list) : undefined
	const shown = one ? [one] : (list ?? [])

	useEffect(() => {
		if (list) return
		let live = true
		loadReleases(getLocale()).then((translated) => {
			if (live) setList(translated)
		})
		return () => {
			live = false
		}
	}, [])

	useEffect(() => {
		document.title = one ? `Vibe v${one.version}: ${one.title}` : `Vibe ${m.changelog()}`
		return () => {
			document.title = 'Vibe'
		}
	}, [one])

	return (
		<main className="site-container pt-14 pb-24 lg:pt-20">
			<header className="border-b border-line pb-10" dir={getTextDirection(getLocale())}>
				<p className="eyebrow text-ink">01 / Vibe</p>
				<h1 className="mt-4 text-[clamp(2.75rem,7vw,4.5rem)] leading-[0.95] font-bold tracking-[-0.05em] text-ink">{m.changelog()}</h1>
				{version && list && !one && <p className="mt-4 text-muted-ink">{m.changelogUnknownVersion({ version })}</p>}
			</header>
			{/* Holds the page's height while translations load, so the footer does not jump up and back. */}
			<div className={cn('mt-10 flex flex-col gap-6', !list && 'min-h-[100vh]')}>
				{shown.map((release) => (
					<Entry key={release.version} release={release} single={Boolean(one)} beta={stable !== null && isNewer(release.version, stable)} />
				))}
			</div>
		</main>
	)
}
