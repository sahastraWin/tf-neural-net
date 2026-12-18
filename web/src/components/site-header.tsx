"use client";

import { SunMoon } from "lucide-react";
import Link from "next/link";
import { usePathname } from "next/navigation";
import { useTheme } from "next-themes";

import { Button } from "@/components/ui/button";
import { cn } from "@/lib/utils";

const PAGES = [
  ["/", "Runs"],
  ["/compare", "Compare"],
  ["/draw", "Draw"],
  ["/train", "Train"],
] as const;

/** The same picture as in icon.svg, in the colours of the theme. */
function Mark() {
  return (
    <svg viewBox="0 0 32 32" className="size-7" aria-hidden>
      <rect width="32" height="32" rx="6" fill="var(--h2)" />
      <path d="M0 24c8-6 10-14 24-15l8-2v19a6 6 0 0 1-6 6H6a6 6 0 0 1-6-6Z" fill="var(--h1)" />
      <path d="M12 32c2-8 8-12 20-13v7a6 6 0 0 1-6 6Z" fill="var(--h0)" />
      <path
        d="M5 6l8 6 4 8 6 5"
        fill="none"
        stroke="var(--trail)"
        strokeWidth="3"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
      <circle cx="23" cy="25" r="3.2" fill="var(--trail)" />
    </svg>
  );
}

export function SiteHeader() {
  const path = usePathname();
  const { resolvedTheme, setTheme } = useTheme();
  return (
    <header className="bg-card sticky top-0 z-20 border-b">
      <div className="mx-auto flex max-w-7xl flex-wrap items-center gap-x-6 px-4 sm:px-6">
        <Link
          href="/"
          className="focus-visible:ring-ring/50 flex h-12 items-center gap-2.5 rounded-sm font-bold tracking-tight outline-none focus-visible:ring-3"
        >
          <Mark />
          tf-neural-net
        </Link>
        <nav
          className="order-last -mx-2 flex w-full sm:order-none sm:mx-0 sm:w-auto"
          aria-label="Pages"
        >
          {PAGES.map(([href, label]) => (
            <Link
              key={href}
              href={href}
              aria-current={path === href ? "page" : undefined}
              className={cn(
                "focus-visible:ring-ring/50 flex h-11 items-center border-b-2 border-transparent px-3 font-medium outline-none focus-visible:ring-3 sm:h-12",
                path === href ? "border-trail" : "text-muted-foreground hover:text-foreground",
              )}
            >
              {label}
            </Link>
          ))}
        </nav>
        <Button
          variant="ghost"
          className="ml-auto size-10"
          aria-label="Switch between light and dark"
          onClick={() => setTheme(resolvedTheme === "dark" ? "light" : "dark")}
        >
          <SunMoon />
        </Button>
      </div>
    </header>
  );
}
