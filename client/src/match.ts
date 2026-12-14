export function result(score: number[], ticks: number, rules: { practice: boolean; kill_limit: number; match_seconds: number }) {
  if (rules.practice || (ticks < rules.match_seconds * 60 && Math.max(...score) < rules.kill_limit)) return "";
  return (score[0] === score[1] ? "Tie" : score[0] > score[1] ? "You win" : "You lose") + " · " + score.join(" – ");
}
