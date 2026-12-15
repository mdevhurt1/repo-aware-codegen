# Pipeline diagram

The two-pass pipeline described in the report's Methods section. Rendered to `figures/fig_pipeline.pdf` with the Mermaid CLI:
`npx -y @mermaid-js/mermaid-cli@11 -i pipeline.mmd -o figures/fig_pipeline.pdf --pdfFit -b white`,
where `pipeline.mmd` is the code block below.

```mermaid
%%{init: {'theme': 'neutral', 'flowchart': {'nodeSpacing': 18, 'rankSpacing': 28}}}%%
flowchart LR
    RB["RepoBench<br/>2,000 examples"]
    CCE["CrossCodeEval<br/>500 held out"]
    CTX["Context builder<br/>method × budget N"]
    LM["DeepSeek-Coder<br/>1.3B / 5.7B, 4-bit"]
    SC["EM · ES<br/>tokens · time"]
    DS["Selector dataset<br/>16 arms, best-ES label"]
    FT["7 pre-generation<br/>features"]
    CLF["LR / GBT<br/>5 repo-grouped folds"]
    POL["Policy<br/>argmax s − λc"]
    EV["ES vs tokens<br/>vs fixed arms"]

    subgraph P1["Pass 1: context methods"]
        CTX --> LM --> SC
    end
    subgraph P2["Pass 2: selector"]
        DS --> CLF --> POL --> EV
        FT --> CLF
    end

    RB --> CTX
    CCE -.->|held-out test| CTX
    SC -->|RepoBench outcomes| DS
    RB --> FT
```
