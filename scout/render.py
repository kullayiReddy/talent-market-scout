def to_markdown(b) -> str:
    r, rec, o, n = b.request, b.recommendations, b.hiring_outlook, b.run_notes
    L = [f"# Talent Market Brief: {r['role']}, {r['location']}", "", "## Summary", b.summary, "",
         f"## Hiring outlook: **{o.label}**", o.reason, "", "## Insights", "",
         "| Finding | Confidence | Postings behind it |", "|---|---|---|"]
    L += [f"| {i.statement} | {i.confidence} | {i.n_postings} |" for i in b.insights]
    L += ["", "## Recommendations", f"- **Suggested title:** {rec.suggested_title}"]
    s = rec.salary_band
    L.append(f"- **Salary band:** {s.currency} {s.low:,.0f} - {s.high:,.0f} per year ({s.basis})" if s
             else "- **Salary band:** not enough postings disclose pay to recommend one")
    L.append(f"- **Lead the job description with:** {', '.join(rec.lead_skills) or 'n/a'}")
    d, p = b.stats["demand"], b.stats["pay"]
    L += ["", "## Evidence", f"- Relevant postings: {d['postings_relevant']} of {d['postings_analysed']} analysed "
          f"({d['postings_fetched']} fetched; API reports ~{d['api_reported_total_matches']} matches)",
          f"- Pay disclosed in {p['postings_with_disclosed_pay']} postings ({p['disclosure_share']:.0%}); "
          f"median {p['currency']} {p['median']:,}" if p["median"] else f"- Pay disclosed in {p['postings_with_disclosed_pay']} postings",
          "- Top employers: " + (", ".join(f"{e['employer']} ({e['postings']})" for e in d["top_employers"][:5]) or "n/a"),
          "- Top skills (share of relevant postings): " + (", ".join(f"{s['skill']} {s['share']:.0%}" for s in b.stats["skills"]["top"][:10]) or "n/a"),
          "", "## Run notes"]
    L += [f"- Asked: {x['question']} -> **{x['answer']}**" for x in n.questions_and_answers] or ["- No clarifying questions needed."]
    L += [f"- Assumption: {a}" for a in n.assumptions]
    L += [f"- Broaden retries used: {n.retries_used}"]
    L += [f"- Note: {w}" for w in n.warnings]
    return "\n".join(L)
