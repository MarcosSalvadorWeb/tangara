# Formato dos dados

O tangara trabalha com **uma tabela larga**: uma linha por observação (em ordem de tempo numa série temporal), uma
coluna por variável, cada valor um estado discreto (inteiro, texto, categoria ou booleano), sem valores ausentes.

| Os dados chegam como | Exemplo | Função |
|---|---|---|
| tabela com coluna de data, digitada à mão | `dia, humor, sono, treino` | `tg.format_data(dados, time="dia")` |
| números escritos como texto | `"7,5"`, `"1.234,5"` | `tg.format_data(dados)` |
| sim/não em várias grafias | `Sim`, `sim`, `S`, `não` | `tg.format_data(dados)` |
| tabela longa | `data, ativo, movimento` | `tg.from_long(dados, time=..., variable=..., value=...)` |
| lista de eventos | `minuto, passador, receptor` | `tg.events_to_table(eventos, slot=...)` |
| variáveis contínuas | preços, temperaturas | `tg.prepare(dados, n_states=3)` |

```{literalinclude} ../../_static/generated/format_raw.txt
:language: none
```

```{literalinclude} ../../_static/generated/format_report.txt
:language: none
```

## Avisos e erros

Os avisos (`tg.TangaraDataWarning`) nunca interrompem a análise e apontam o que pode enviesá-la: linhas fora da
ordem do tempo (`X.sort_index()`), tempos repetidos (agregue), grafias diferentes de um mesmo estado
(`tg.format_data`), estados com menos de 5 observações (junte estados), poucas linhas. Os erros dizem a coluna, o
problema e o comando que o resolve. Valores ausentes: remova as linhas (`missing="drop"`) ou trate "ausente" como um
estado (`missing="state"`). Preencher valores ausentes não faz parte do preparo; veja o extra
[Posso usar isso para dados faltantes?](faltantes.md).
