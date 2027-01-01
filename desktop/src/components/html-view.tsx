import { m } from '~/paraglide/messages.js'
import { Segment, formatTimestamp } from '~/lib/transcript'
import { NamedPath } from '~/lib/types'
import { Preference } from '~/providers/preference'

interface HTMLViewProps {
	segments: Segment[]
	file: NamedPath
	preference: Preference
}

export function formatDuration(start: number, stop: number, direction: 'rtl' | 'ltr' = 'ltr') {
	const startFmt = formatTimestamp(start, false, '', false)
	const stopFmt = formatTimestamp(stop, false, '', false)
	const duration = `${startFmt} --> ${stopFmt}`

	if (direction === 'rtl') {
		return `\u202B${duration}\u202C` // Use Unicode characters for right-to-left embedding
	}
	return duration
}

export default function HTMLView({ segments, file, preference }: HTMLViewProps) {
	const palette =
		preference.theme === 'dark'
			? { paper: '#191919', ink: '#F3F2EE', metal: '#2B2B2B', line: '#44443F', signal: '#FF5A36', onSignal: '#191919', mutedInk: '#B5B5AC' }
			: { paper: '#F3F2EE', ink: '#191919', metal: '#D9D9D3', line: '#C8C8C0', signal: '#FF5A36', onSignal: '#191919', mutedInk: '#5F5F59' }
	return (
		<div
			autoCorrect="off"
			contentEditable={true}
			dir={preference.textAreaDirection}
			className="html printable form-html-view"
			style={{
				boxSizing: 'border-box',
				padding: '24px',
				minHeight: '90vh',
				maxWidth: '1000px',
				margin: 'auto',
				border: `1px solid ${palette.line}`,
				borderRadius: 0,
				background: palette.metal,
				color: palette.ink,
				fontFamily: 'Arial, Helvetica, sans-serif',
				fontSize: '16px',
				lineHeight: 1.6,
				outline: 'none',
			}}>
			<h1
				style={{
					margin: 0,
					padding: '24px 24px 16px',
					borderBottom: `4px solid ${palette.signal}`,
					background: palette.paper,
					color: palette.ink,
					fontSize: 'clamp(32px, 6vw, 56px)',
					fontWeight: 700,
					letterSpacing: '-0.045em',
					lineHeight: 1.05,
					textAlign: preference.textAreaDirection === 'rtl' ? 'right' : 'left',
					overflowWrap: 'anywhere',
				}}>
				{file?.name}
			</h1>
			{segments.map((segment) => (
				<div
					key={segment.text}
					className="segment"
					style={{
						margin: 0,
						padding: '20px 24px',
						borderBottom: `1px solid ${palette.line}`,
						borderRadius: 0,
						background: palette.paper,
						color: palette.ink,
						fontSize: '16px',
						lineHeight: 1.6,
						display: 'flex',
						flexDirection: 'column',
					}}>
					<div style={{ marginBottom: '10px' }}>
						<div
							className="timestamp"
							style={{
								display: 'block',
								boxSizing: 'border-box',
								width: 'fit-content',
								maxWidth: '100%',
								marginBottom: '6px',
								padding: '4px 6px',
								border: `1px solid ${palette.line}`,
								borderRadius: 0,
								background: palette.metal,
								color: palette.mutedInk,
								fontFamily: 'ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace',
								fontSize: '10px',
								fontWeight: 600,
								letterSpacing: '0.1em',
								lineHeight: 1.4,
								textTransform: 'uppercase',
							}}>
							{formatDuration(segment.start, segment.stop)}
							{segment.speaker != null && (
								<span style={{ marginInlineStart: '8px', fontWeight: 600 }}>
									{m.speakerPrefix()} {segment.speaker + 1}
								</span>
							)}
						</div>
						{segment.text}
					</div>
				</div>
			))}
			<style>{`
				.html.form-html-view::selection, .html.form-html-view ::selection { background: ${palette.signal}; color: ${palette.onSignal}; }
				@media screen { .html.form-html-view { box-shadow: 6px 6px 0 ${palette.signal}; } }
			`}</style>
		</div>
	)
}
