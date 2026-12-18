/** The heading of a page, one line on what it is for, and its main control on the right. */
export function PageTitle({
  title,
  about,
  children,
}: {
  title: string;
  about: string;
  children?: React.ReactNode;
}) {
  return (
    <div className="mb-5 flex flex-wrap items-end justify-between gap-x-6 gap-y-3">
      <div>
        <h1 className="text-[1.75rem] leading-tight font-bold tracking-[-0.02em]">{title}</h1>
        <p className="text-muted-foreground mt-1 max-w-[70ch]">{about}</p>
      </div>
      {children}
    </div>
  );
}
