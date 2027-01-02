import { Toaster as Sonner } from 'sonner'
import { getTextDirection } from '~/paraglide/runtime.js'

type ToasterProps = React.ComponentProps<typeof Sonner>

const Toaster = ({ ...props }: ToasterProps) => {
	return (
		<Sonner
			dir={getTextDirection()}
			theme="system"
			className="toaster group"
			toastOptions={{
				classNames: {
					// A modal dialog turns the pointer off for the rest of the page; toasts stay clickable.
					toast: 'group toast pointer-events-auto rounded-none border border-border bg-card text-card-foreground shadow-hard',
					title: 'text-sm font-semibold',
					description: 'text-sm text-muted-foreground',
					actionButton: 'rounded-none bg-primary text-primary-foreground shadow-hard-sm hover:bg-primary/90',
					cancelButton: 'rounded-none bg-secondary text-secondary-foreground hover:bg-secondary/85',
					success: 'border-success/50 bg-success/10 text-foreground',
					error: 'border-destructive/50 bg-destructive/10 text-foreground',
					warning: 'border-warning/50 bg-warning/10 text-foreground',
					info: 'border-primary/50 bg-primary/10 text-foreground',
				},
			}}
			{...props}
		/>
	)
}

export { Toaster }
