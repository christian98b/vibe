import { cn } from '~/lib/style'

export function Spinner({ className }: { className?: string }) {
	// Circular is functional here (a loading indicator), so rounded-full stays.
	// Reduced motion gets a static dimmed ring instead of the spin.
	return (
		<div className={cn('size-4 rounded-full border-2 border-current border-t-transparent motion-safe:animate-spin motion-reduce:opacity-40', className)} />
	)
}
