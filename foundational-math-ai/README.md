# Matemática fundamental para IA: dez pilotos

Dez experimentos independentes, exploratórios e reproduzíveis sobre fundamentos de aprendizado de máquina. Cada seção apresenta a pergunta, o desenho, resultados observados, limitações e links para o gráfico e os dados agregados. **Não são demonstrações gerais nem estudos conclusivos.**

## Resultados em resumo

| # | Tema | Principal observação neste piloto | Artefatos |
|---|---|---|---|
| 1 | Distância entre distribuições | Distâncias no espaço de representações e erro tiveram correlações de Spearman entre 0,58 e 0,60 em nove condições dependentes. | [Gráfico](results/01-metric-shift/figure.png) · [Dados](results/01-metric-shift/summary.json) |
| 6 | Compressão de pesos de LLM | SVD de posto 64 em **uma** matriz preservou a perplexidade aproximadamente, reduzindo apenas 0,139% dos parâmetros totais. | [Gráfico](results/06-low-rank-llm/figure.png) · [Dados](results/06-low-rank-llm/summary.json) |
| 7 | Redes como sistemas dinâmicos | Euler e Heun tiveram acurácia limpa de aproximadamente 94,8–94,9% em HAR, com uma semente. | [Gráfico](results/07-neural-dynamics/figure.png) · [Dados](results/07-neural-dynamics/summary.json) |
| 11 | Simetria e invariância | Rotação no treinamento não melhorou a acurácia para +30° nesta execução. | [Gráfico](results/11-symmetry/figure.png) · [Dados](results/11-symmetry/summary.json) |
| 12 | Dimensão efetiva | A razão de participação espectral variou entre redes; correlação exploratória com acurácia: 0,643. | [Gráfico](results/12-intrinsic-dimension/figure.png) · [Dados](results/12-intrinsic-dimension/summary.json) |
| 13 | Esparsidade e pruning | Com 50% dos pesos zerados, magnitude manteve 80,1% de acurácia; uma máscara aleatória teve 47,0%. | [Gráfico](results/13-sparsity/figure.png) · [Dados](results/13-sparsity/summary.json) |
| 17 | Incerteza de Laplace | MAP, Laplace e ensemble tiveram acurácias próximas, entre 85,8% e 86,1%. | [Gráfico](results/17-laplace-uncertainty/figure.png) · [Dados](results/17-laplace-uncertainty/summary.json) |
| 18 | Calibração de probabilidades | ECE caiu de 0,0164 para 0,0088 com Platt e 0,0081 com isotônica; a leitura depende também de Brier e NLL. | [Gráfico](results/18-probability-calibration/figure.png) · [Dados](results/18-probability-calibration/summary.json) |
| 19 | Double descent | Erro de teste atingiu um pico perto de 256 parâmetros de features para 256 observações e diminuiu depois. | [Gráfico](results/19-double-descent/figure.png) · [Dados](results/19-double-descent/summary.json) |
| 24 | Detecção OOD | CIFAR-10 versus SVHN resultou em AUROC de 0,568–0,570, próximo do acaso. | [Gráfico](results/24-ood-detection/figure.png) · [Dados](results/24-ood-detection/summary.json) |

## 1. Distância entre distribuições e queda de desempenho

**Pergunta.** O afastamento entre distribuições de representações acompanha o erro sob perturbação?

**Método.** Uma CNN pequena foi treinada com 3.400 exemplos de CIFAR-10. A referência contém 600 imagens de validação; o teste contém 600 imagens submetidas a nove condições: sem transformação, rotações, brilho e ruído. Sobre os embeddings da CNN, calculamos distância de Wasserstein fatiada com 64 projeções fixas e MMD² RBF enviesada; a largura do kernel é definida apenas pela referência. A correlação de Spearman relaciona cada distância ao erro de classificação.

**Resultado.** ρ = 0,583 para Wasserstein fatiada e 0,600 para MMD². Sem transformação, a acurácia nas 600 imagens foi 27,5%; com ruído de desvio 0,12, 17,7%.

**Limites.** A mesma amostra de teste aparece em todas as condições: os nove pontos não são independentes. As distâncias dependem da representação de uma CNN fraca; correlação não implica causalidade nem garante detecção de todos os shifts. Não há intervalos de confiança.

![Distância entre distribuições e erro](results/01-metric-shift/figure.png)

## 6. Compressão de pesos de LLM por baixo posto

**Pergunta.** Qual é o efeito de aproximar uma matriz de atenção por uma fatoração de baixo posto?

**Método.** No modelo [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct), revisão `7ae557604adf67be50417f59c2c2f167def9a775`, substituímos somente `q_proj` da primeira camada, de dimensão 896 × 896, por duas matrizes densas com bias preservado. Comparamos SVD truncada de postos 64, 128 e 256 ao modelo original e a um subespaço aleatório de posto 128. Avaliamos um prefixo de 1.024 tokens do teste WikiText-2 raw em blocos independentes de 128: são pontuados 1.016 tokens, sem as transições entre blocos.

**Resultado.** Perplexidade original: 30,263; SVD posto 64: 30,274; SVD posto 128: 30,242; subespaço aleatório posto 128: 34,702. O posto 64 reduz aproximadamente **0,139% dos 494 milhões de parâmetros totais**, não 0,139% apenas da matriz.

**Limites.** Uma única matriz e um prefixo curto não demonstram qualidade em tarefas práticas nem compressão substancial do modelo completo. Os fatores continuam densos. Os tempos registrados são de uma única execução por condição e não comprovam aceleração.

![Compressão e perplexidade](results/06-low-rank-llm/figure.png)

## 7. Redes neurais como sistemas dinâmicos

**Pergunta.** Diferentes discretizações de um campo compartilhado alteram acurácia e robustez a ruído?

**Método.** Treinamos redes com atualizações residuais que discretizam um campo aprendido: Euler com 4 e 8 passos e Heun com 4 passos, por 12 épocas. Em UCI HAR há 16 participantes no treino, 5 na validação e 9 no teste oficial. O normalizador é ajustado no treino; adicionamos o mesmo ruído gaussiano às features padronizadas de teste em todas as condições.

**Resultado.** No teste limpo, Euler-4 atingiu 94,91%, Euler-8 94,77% e Heun-4 94,84%. Para desvio de ruído 0,4, atingiram respectivamente 92,94%, 92,98% e 93,21%.

**Limites.** Uma semente, mesmo número de épocas e mesma inicialização não isolam todos os efeitos de treinamento. Euler-8 e Heun-4 fazem oito avaliações do campo, mas isso não garante tempo de execução igual. Janelas do mesmo participante são dependentes e diferenças pequenas não têm intervalo de confiança.

![Discretização e perturbação](results/07-neural-dynamics/figure.png)

## 11. Simetria e invariância

**Pergunta.** Augmentação por rotações ajuda uma CNN a manter o desempenho em imagens rotacionadas?

**Método.** Comparamos duas CNNs de mesma arquitetura e número de épocas: uma sem augmentação e outra com ângulos de treinamento entre −20° e +20°. No teste, 800 imagens de CIFAR-10 são rotacionadas entre −30° e +30°, com interpolação e preenchimento por zeros.

**Resultado.** Sem rotação, a acurácia foi 28,0% sem augmentação e 27,0% com augmentação. Em +30°, foi 26,0% e 24,4%, respectivamente.

**Limites.** Um único treinamento por condição e uma CNN de baixa acurácia não permitem concluir que augmentação é ineficaz em geral. Algumas rotações podem alterar a interpretabilidade ou inserir bordas artificiais. Augmentação não garante invariância matemática exata nem equivariância da arquitetura.

![Rotação e acurácia](results/11-symmetry/figure.png)

## 12. Dimensão efetiva das representações

**Pergunta.** Como o espectro das ativações varia com largura e desempenho da rede?

**Método.** Em Fashion-MNIST, treinamos oito MLPs com larguras 16, 32, 64 e 128 e duas sementes cada. O espectro é calculado em 1.000 imagens de validação; a acurácia é medida em 3.000 imagens de teste. Para autovalores λ da covariância das ativações, a razão de participação é `(Σλ)² / Σλ²`.

**Resultado.** As razões ficaram aproximadamente entre 2,39 e 3,16; a correlação de Spearman com acurácia de teste foi 0,643 nas oito execuções.

**Limites.** Essa é uma medida espectral linear de dimensão **efetiva**, não uma estimativa geral da dimensão intrínseca não linear. As observações reutilizam dados e variam também em largura e semente; a correlação é descritiva, sem evidência causal ou intervalo de confiança.

![Espectro e dimensão efetiva](results/12-intrinsic-dimension/figure.png)

## 13. Esparsidade e pruning

**Pergunta.** Remover pesos de menor magnitude preserva mais acurácia que remover pesos aleatoriamente?

**Método.** Na MLP Fashion-MNIST de largura 64 e semente 2026, zeramos globalmente 0%, 25%, 50%, 75%, 90% e 95% dos pesos, sem retreino. Comparamos magnitude a três máscaras aleatórias por fração; biases não são podados.

**Resultado.** A acurácia original foi 79,9%. Com 50% dos pesos zerados, foi 80,1% por magnitude e 47,0% para uma das três máscaras aleatórias; o gráfico mostra média e faixa das máscaras.

**Limites.** É uma única rede treinada e não há avaliação de fine-tuning, estrutura, quantização ou outras arquiteturas. Os tensores permanecem densos: não foram medidas economia real de memória nem aceleração.

![Pruning por magnitude e aleatório](results/13-sparsity/figure.png)

## 17. Incerteza bayesiana aproximada por Laplace

**Pergunta.** Como uma aproximação gaussiana local se compara a uma estimativa pontual e a um ensemble?

**Método.** Para distinguir sentado de pé em UCI HAR, padronizamos com estatísticas de treino, ajustamos PCA de 16 componentes no treino e regressão logística regularizada, incluindo intercepto penalizado. A Hessiana no ótimo define uma aproximação de Laplace; usamos 300 amostras de parâmetros. O baseline de ensemble reúne oito regressões treinadas com bootstrap de participantes. Treino e teste têm respectivamente 1.998 e 1.023 janelas; os participantes não se sobrepõem.

**Resultado.** Acurácia: MAP 85,83%, Laplace 85,92% e ensemble 86,12%. O gráfico compara confiabilidade e taxa de erro por faixas do desvio-padrão das probabilidades de Laplace.

**Limites.** A aproximação gaussiana é local e depende do modelo e da regularização; não é uma decomposição exata da incerteza epistêmica. O bootstrap reamostra sujeitos de treino, mas não fornece intervalo de confiança de teste. Janelas de um participante são dependentes.

![Laplace e confiabilidade](results/17-laplace-uncertainty/figure.png)

## 18. Calibração de probabilidades

**Pergunta.** Platt e isotônica melhoram a confiabilidade das probabilidades de uma floresta?

**Método.** Em Bank Marketing, excluímos `duration`, indisponível antes do fim da ligação. O split estratificado por linha contém 27.126 exemplos de treino, 9.042 de calibração e 9.043 de teste. A floresta é ajustada no treino; Platt e isotônica são ajustadas apenas na calibração. Comparamos também a probabilidade constante da prevalência de treino. ECE usa 10 bins de largura igual.

| Método | ECE ↓ | Brier ↓ | NLL ↓ |
|---|---:|---:|---:|
| Floresta | 0,01636 | 0,08129 | 0,28414 |
| Platt | 0,00877 | 0,08092 | 0,28316 |
| Isotônica | 0,00806 | 0,08118 | 0,28748 |
| Prevalência constante | 0,000024 | 0,10331 | 0,36090 |

**Interpretação.** A baseline constante ilustra que ECE baixo, por si só, não significa boa discriminação. A isotônica melhorou ECE neste teste, mas teve NLL pior que a floresta original.

**Limites.** Um split aleatório por linha não controla repetição de clientes, pois não há identificadores no arquivo usado; também não é avaliação temporal. ECE depende dos bins, e diferenças pequenas não têm intervalo de confiança.

![Curvas de confiabilidade](results/18-probability-calibration/figure.png)

## 19. Double descent

**Pergunta.** Existe um pico de erro de teste perto do limiar de interpolação?

**Método.** Usamos as classes 0 e 6 do Fashion-MNIST, 256 imagens de treino e 600 de teste. Features aleatórias cossenoidais aninhadas variam de 16 a 512 dimensões; os coeficientes são ajustados por mínimos quadrados de norma mínima. Comparamos rótulos originais a aproximadamente 10% de rótulos de treino invertidos, em três sementes. O teste nunca é corrompido.

**Resultado.** A mediana do MSE de teste sem ruído foi 1,060 com 128 features, 274,774 com 256 e 1,683 com 512. Com ruído, foi 1,480, 455,440 e 2,615. O gráfico apresenta a mediana e o intervalo mínimo–máximo das três sementes, com escala logarítmica para teste.

**Limites.** As mesmas imagens são usadas nas três sementes; apenas features e inversões variam. O pico é sensível ao condicionamento numérico e não demonstra o mesmo comportamento em todas as redes, datasets ou regimes.

![Double descent](results/19-double-descent/figure.png)

## 24. Detecção fora da distribuição

**Pergunta.** Confiança softmax ou energia separam imagens ID de imagens OOD?

**Método.** A CNN treinada em CIFAR-10 é testada em 800 imagens CIFAR-10 ID e 800 imagens SVHN de dígitos OOD. Comparamos máximo softmax e log-sum-exp dos logits, equivalente à energia negativa com temperatura 1. O limiar é o percentil 5 do score em 600 imagens ID de validação; imagens OOD não escolhem o limiar.

**Resultado.** AUROC: 0,568 para máximo softmax e 0,570 para energia negativa; acaso equivale a 0,5. Nos limiares definidos, as taxas de aceitação OOD foram 85,75% e 95,63%, respectivamente.

**Limites.** A CNN atinge apenas 28% de acurácia limpa no teste ID; os detectores são fracos neste piloto. AUPR usa teste balanceado entre ID e OOD e depende da prevalência. Um único par de datasets e uma semente não sustentam conclusões gerais.

![Distribuição de scores OOD](results/24-ood-detection/figure.png)

## Dados e reprodução

Fontes públicas: [Fashion-MNIST](https://huggingface.co/datasets/zalando-datasets/fashion_mnist), [CIFAR-10](https://huggingface.co/datasets/uoft-cs/cifar10), [SVHN](https://huggingface.co/datasets/ufldl-stanford/svhn), [UCI HAR](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones), [UCI Bank Marketing](https://archive.ics.uci.edu/dataset/222/bank+marketing) e [WikiText-2](https://huggingface.co/datasets/Salesforce/wikitext). Consulte as licenças de cada fonte antes de reutilizar os dados ou o modelo. Os arquivos não são incluídos nos resultados.

Requisitos: Python 3.12, CPU, espaço para dados e pesos do modelo. As versões instaladas estão em [`requirements.txt`](requirements.txt). Em um ambiente virtual:

```bash
python -m pip install -r requirements.txt
python download_data.py
python -m unittest -v
```

O downloader confere SHA-256 de cada arquivo; se uma fonte móvel mudar, a verificação falhará explicitamente. Para o piloto de LLM, carregue previamente o snapshot fixado no cache do Hugging Face; o experimento usa `local_files_only=True`:

```bash
python -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen2.5-0.5B-Instruct', revision='7ae557604adf67be50417f59c2c2f167def9a775')"
```

Execute cada grupo em um **diretório novo**, pois os scripts não sobrescrevem resultados existentes:

```bash
python cifar.py --output reproductions/cifar
python fashion.py --output reproductions/fashion
python tabular.py --output reproductions/tabular
python language.py --output reproductions/language
```

Semente principal: 2026; padrões: 3 threads, 10 épocas para CIFAR, 8 para Fashion, 12 para HAR e 1.024 tokens para o LLM. Os comandos geram um `summary.json` e um `figure.png` por estudo. Pequenas diferenças numéricas entre hardware ou versões são possíveis. Gráficos e dados agregados armazenados aqui correspondem à execução descrita. Não há intervalos de confiança; as faixas explícitas mostram mínimo–máximo entre sementes ou máscaras.

## Referências metodológicas

- Gretton et al., [A Kernel Two-Sample Test](https://jmlr.org/papers/v13/gretton12a.html), 2012.
- Eckart e Young, [The Approximation of One Matrix by Another of Lower Rank](https://doi.org/10.1007/BF02288367), 1936.
- Chen et al., [Neural Ordinary Differential Equations](https://arxiv.org/abs/1806.07366), 2018.
- Cohen e Welling, [Group Equivariant Convolutional Networks](https://arxiv.org/abs/1602.07576), 2016.
- Ansuini et al., [Intrinsic Dimension of Data Representations in Deep Neural Networks](https://arxiv.org/abs/1905.12784), 2019. A métrica usada aqui é diferente: participação espectral.
- Han et al., [Learning both Weights and Connections for Efficient Neural Networks](https://arxiv.org/abs/1506.02626), 2015.
- Daxberger et al., [Laplace Redux: Effortless Bayesian Deep Learning](https://arxiv.org/abs/2106.14806), 2021.
- Guo et al., [On Calibration of Modern Neural Networks](https://arxiv.org/abs/1706.04599), 2017.
- Belkin et al., [Reconciling Modern Machine-Learning Practice and the Classical Bias–Variance Trade-Off](https://arxiv.org/abs/1812.11118), 2019.
- Hendrycks e Gimpel, [A Baseline for Detecting Misclassified and Out-of-Distribution Examples](https://arxiv.org/abs/1610.02136), 2017; Liu et al., [Energy-based Out-of-distribution Detection](https://arxiv.org/abs/2010.03759), 2020.
