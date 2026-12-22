export const dateLabel = (isoDate?: string | null) => {
  if (!isoDate) return "Date inconnue";
  const date = new Date(isoDate);
  if (Number.isNaN(date.getTime())) return "Date inconnue";
  return new Intl.DateTimeFormat("fr-FR", {
    day: "numeric",
    month: "short",
    year: "numeric",
  }).format(date);
};
