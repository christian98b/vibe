import * as React from 'react'
import { cva, type VariantProps } from 'class-variance-authority'

import { cn } from '~/lib/style'

const badgeVariants = cva(
	'inline-flex items-center rounded-none border px-2.5 py-0.5 font-mono text-[10px] font-medium uppercase leading-none tracking-[0.08em] transition-colors focus:outline-none focus:ring-2 focus:ring-ring focus:ring-offset-2',
	{
		variants: {
			variant: {
				default: 'border-signal bg-signal text-on-signal shadow-hard-sm',
				secondary: 'border-line bg-metal text-ink',
				destructive: 'border-destructive bg-destructive text-destructive-foreground shadow-hard-sm',
				outline: 'border-line bg-transparent text-foreground',
			},
		},
		defaultVariants: {
			variant: 'default',
		},
	},
)

export interface BadgeProps extends React.HTMLAttributes<HTMLDivElement>, VariantProps<typeof badgeVariants> {}

function Badge({ className, variant, ...props }: BadgeProps) {
	return <div className={cn(badgeVariants({ variant }), className)} {...props} />
}

export { Badge, badgeVariants }
