export function GradeFeedback({ feedback }: { feedback: string }) {
  return <div className="space-y-1" aria-label="Retour de correction">
    {feedback.split("\n").filter(Boolean).map((line) => {
      const separator = line.indexOf(" : ");
      const title = separator >= 0 ? line.slice(0, separator) : "Retour";
      const text = separator >= 0 ? line.slice(separator + 3) : line;
      return <p key={line}><strong>{title}</strong> : {text}</p>;
    })}
  </div>;
}
