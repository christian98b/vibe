import { useEffect, useState } from 'react'
import DocViewer from '~/components/DocViewer'
import { cn } from '~/lib/style'
import { docs as englishDocs, loadDocs, slugs, type Doc, type Slug } from '~/lib/docs'
import { m } from '~/paraglide/messages.js'
import { getLocale, getTextDirection, type Locale } from '~/paraglide/runtime.js'

const label: Record<Slug, () => string> = {
	install: () => m.docsInstall(),
	models: () => m.docsModels(),
}

function slugFromHash(hash: string): Slug {
	const wanted = hash.replace('#', '').toLowerCase()
	return slugs.find((slug) => slug === wanted) ?? slugs[0]
}

export default function Docs() {
	// The English pages paint immediately; this locale's translations swap in once fetched.
	const [pages, setPages] = useState<Doc[]>(englishDocs)
	const [slug, setSlug] = useState<Slug>(slugs[0])
	const shown = pages.find((doc) => doc.slug === slug) ?? pages[0]
	// The language switcher changes locale without a reload, so refetch when it does.
	const locale = getLocale()

	useEffect(() => {
		let live = true
		loadDocs(locale).then((translated) => {
			if (live) setPages(translated)
		})
		return () => {
			live = false
		}
	}, [locale])

	useEffect(() => {
		if (window.location.hash) setSlug(slugFromHash(window.location.hash))

		const onHashChange = () => setSlug(slugFromHash(window.location.hash))
		window.addEventListener('hashchange', onHashChange)

		return () => window.removeEventListener('hashchange', onHashChange)
	}, [])

	return (
		<main className="site-container pt-14 pb-24 lg:pt-20" dir={getTextDirection(locale)}>
			<header className="border-b border-line pb-10">
				<p className="eyebrow text-ink">01 / Documentation</p>
				<h1 className="mt-4 max-w-[18ch] text-[clamp(2.75rem,7vw,4.5rem)] leading-[0.95] font-bold tracking-[-0.05em] text-ink text-balance">
					{m.vibeDocumentation()}
				</h1>
			</header>

			<div className="mt-10 flex flex-col gap-10 lg:flex-row lg:gap-14">
				<nav className="flex shrink-0 flex-row flex-wrap gap-1 self-start rounded-none border border-line bg-metal p-2 shadow-hard-sm lg:sticky lg:top-24 lg:h-fit lg:max-h-[calc(100dvh-8rem)] lg:w-44 lg:flex-col lg:overflow-y-auto">
					{slugs.map((entry, index) => (
						<button
							key={entry}
							type="button"
							onClick={() => {
								setSlug(entry)
								window.location.hash = entry
							}}
							className={cn(
								'flex cursor-pointer items-center gap-2 rounded-none border px-3 py-2 text-start text-[13px] transition-colors focus-visible:ring-[3px] focus-visible:ring-ring focus-visible:outline-none',
								entry === slug
									? 'border-line bg-paper font-medium text-ink shadow-hard-sm'
									: 'border-transparent text-muted-ink hover:border-line hover:bg-paper hover:text-ink',
							)}>
							<span aria-hidden className="font-mono text-[10px] tracking-[0.08em] text-muted-ink">
								{String(index + 1).padStart(2, '0')}
							</span>
							{label[entry]()}
						</button>
					))}
				</nav>

				{/* An untranslated page stays English, so the article follows its own direction. */}
				<div
					className="min-w-0 flex-1 rounded-none border border-line bg-paper p-5 text-ink shadow-hard-sm sm:p-8"
					dir={getTextDirection(shown.locale as Locale)}>
					<DocViewer content={shown.markdown} />
				</div>
			</div>
		</main>
	)
}
