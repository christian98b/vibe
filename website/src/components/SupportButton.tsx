import { m } from '../paraglide/messages.js'
import { Button } from '~/components/ui/button'
import Heart from '~/icons/Heart'

interface SupportButtonProps {
	onOpenKofi: () => void
}

export default function SupportButton({ onOpenKofi }: SupportButtonProps) {
	return (
		<Button
			onClick={onOpenKofi}
			className="cursor-pointer rounded-none border border-ink bg-signal text-on-signal shadow-hard-sm transition-[box-shadow,background-color] duration-150 hover:bg-signal/90 hover:shadow-hard">
			<Heart className="size-4 fill-current text-current" />
			{m['support-project']()}
		</Button>
	)
}
