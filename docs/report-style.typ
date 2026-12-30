// Оформление из report_1-4/report.tex. Размеры страницы и титула заданы в миллиметрах.
#let report-layout(body) = {
  set page(paper: "a4", margin: (left: 30mm, right: 15mm, y: 20mm), numbering: none)
  set text(lang: "ru", font: ("Times New Roman", "Liberation Serif", "Nimbus Roman"), size: 14pt,
           hyphenate: false)
  set par(justify: true, leading: 0.67em, spacing: 0.32em,
          first-line-indent: (amount: 12.5mm, all: true))
  show math.equation: set text(font: ("Cambria Math", "New Computer Modern Math"))
  show raw: set text(font: ("Lucida Console", "DejaVu Sans Mono"), size: 11pt)
  show heading: it => block(width: 100%, above: 9pt, below: 19pt, inset: (top: 1.5pt), sticky: true)[
    #set par(first-line-indent: 0pt)
    #h(12.5mm)#text(size: if it.level == 1 {16pt} else {14pt}, weight: "bold", it.body)
  ]
  body
}

#let cover(titles, course: false) = page(margin: 0mm, numbering: none)[
  #set par(first-line-indent: 0pt, justify: false)
  #let row(y, size, body, pos: center, bold: false) = place(top + left, dx: 30mm, dy: y,
    block(width: 165mm, align(pos, text(size: size, weight: if bold {"bold"} else {"regular"}, body))))
  #let rule = box(width: 61mm, stroke: (bottom: 0.45pt), height: 1pt)
  #row(20mm, 14pt)[ФЕДЕРАЛЬНОЕ ГОСУДАРСТВЕННОЕ ОБРАЗОВАТЕЛЬНОЕ]
  #row(26.55mm, 14pt)[УЧРЕЖДЕНИЕ ВЫСШЕГО ОБРАЗОВАНИЯ]
  #row(37.8mm, 14pt)[МОСКОВСКИЙ АВИАЦИОННЫЙ ИНСТИТУТ]
  #row(47.8mm, 14pt)[(НАЦИОНАЛЬНЫЙ ИССЛЕДОВАТЕЛЬСКИЙ УНИВЕРСИТЕТ)]
  #for (i, title) in titles.enumerate() {
    row(87mm + i * (if course {9mm} else {11mm}), 16pt, title, bold: true)
  }
  #let signature(y) = {
    row(y, 12pt, rule, pos: right)
    row(y + 3mm, 8pt, box(width: 61mm, align(center)[подпись, дата]), pos: right)
  }
  #row(164mm, 12pt, pos: right)[Выполнил студент группы М8О-408Б-23]
  #row(171mm, 12pt, pos: right)[Ибрагимов Далгат Магомедалиевич]
  #signature(182mm)
  #row(195mm, 12pt, pos: right)[Проверил и принял]
  #signature(206mm)
  #row(219mm, 12pt, pos: right)[с оценкой #rule]
  #row(264.5mm, 12pt)[Москва, 2026]
]

#let section-heading(body) = heading(level: 1, body)
#let lab-heading(number) = {
  pagebreak(weak: true)
  section-heading[Лабораторная работа № #number]
}

#let task(body) = par[#emph[Задание:] #body]
#let solution(body) = {
  v(5pt, weak: true)
  par[#underline(emph[Описание решения:]) #body]
}
#let block-title(body) = block(above: 9pt, below: 4pt, sticky: true)[
  #set par(first-line-indent: 0pt)
  #h(12.5mm)#underline(emph(body))
]

#let listing(source) = block(width: 100%, breakable: true)[
  #set par(first-line-indent: 0pt, justify: false, leading: 2.4pt, spacing: 0pt)
  #set text(size: 11pt)
  #raw(source.trim(at: end), block: true)
]

#let head(..cells) = table.header(..cells.pos().map(cell => strong(cell)))
#let result-table(n, ..cells) = block(width: 100%, breakable: true)[
  #set par(first-line-indent: 0pt, justify: false)
  #set text(size: 11pt)
  #align(center, table(columns: n, align: center, inset: (x: 4pt, y: 3pt), stroke: .4pt,
    ..cells.pos()))
]

#let plot(graphic, caption) = block(width: 100%, breakable: false, above: 8pt, below: 8pt)[
  #set par(first-line-indent: 0pt, justify: false)
  #align(center, if type(graphic) == str {image(graphic, width: 100%)} else {graphic})
  #align(center, text(size: 12pt, caption))
]
