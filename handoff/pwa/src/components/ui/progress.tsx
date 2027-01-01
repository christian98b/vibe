'use client'

import * as React from 'react'
import * as ProgressPrimitive from '@radix-ui/react-progress'

import { cn } from '~/lib/style'

const Progress = React.forwardRef<React.ElementRef<typeof ProgressPrimitive.Root>, React.ComponentPropsWithoutRef<typeof ProgressPrimitive.Root>>(
	({ className, value, ...props }, ref) => (
		<ProgressPrimitive.Root ref={ref} className={cn('relative h-2 w-full overflow-hidden rounded-none border border-line bg-metal', className)} {...props}>
			{/* Width (not translateX) so the fill grows from the inline-start edge — RTL-safe. */}
			<ProgressPrimitive.Indicator className="h-full bg-signal transition-[width] duration-200 ease-out" style={{ width: `${value || 0}%` }} />
		</ProgressPrimitive.Root>
	),
)
Progress.displayName = ProgressPrimitive.Root.displayName

export { Progress }
