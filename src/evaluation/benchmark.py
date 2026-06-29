"""
Etapa 5: Dataset de benchmark para avaliação experimental.
Conjunto de perguntas representativas do domínio de crédito rural.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class BenchmarkQuestion:
    """Pergunta anotada para avaliação do sistema RAG."""
    question_id: str
    question: str
    category: str          # MCR, SCR, IRPF, GERAL, AUTORIZACAO, FUNCAFE, ANALISE, INSTRUMENTOS, GARANTIAS
    reference_answer: str  # Resposta de referência (ground truth)
    keywords: list[str]    # Termos esperados na resposta


# Dataset de perguntas representativas do domínio
BENCHMARK_QUESTIONS: list[BenchmarkQuestion] = [

    # ── MCR - Manual de Crédito Rural ─────────────────────────────────────────
    BenchmarkQuestion(
        question_id="MCR_001",
        question="O que é o Manual de Crédito Rural (MCR) e qual sua finalidade?",
        category="MCR",
        reference_answer="O Manual de Crédito Rural (MCR) é o documento normativo do Banco Central do Brasil que reúne as regras e condições para concessão de crédito rural no país.",
        keywords=["Manual", "Crédito Rural", "Banco Central", "normas", "condições"],
    ),
    BenchmarkQuestion(
        question_id="MCR_002",
        question="Quais são as finalidades do crédito rural?",
        category="MCR",
        reference_answer="O crédito rural destina-se ao financiamento de custeio, investimento e comercialização de atividades agropecuárias.",
        keywords=["custeio", "investimento", "comercialização", "agropecuário"],
    ),
    BenchmarkQuestion(
        question_id="MCR_003",
        question="Quem pode ser beneficiário do crédito rural?",
        category="MCR",
        reference_answer="Podem ser beneficiários do crédito rural produtores rurais (pessoas físicas e jurídicas), cooperativas e associações de produtores rurais.",
        keywords=["produtor rural", "pessoa física", "pessoa jurídica", "cooperativa"],
    ),
    BenchmarkQuestion(
        question_id="MCR_004",
        question="O que é o Programa Nacional de Fortalecimento da Agricultura Familiar (PRONAF)?",
        category="MCR",
        reference_answer="O PRONAF é um programa de crédito rural destinado ao fortalecimento da agricultura familiar, com condições diferenciadas de taxa de juros e prazos.",
        keywords=["PRONAF", "agricultura familiar", "juros", "programa"],
    ),
    BenchmarkQuestion(
        question_id="MCR_005",
        question="Quais documentos são exigidos para obtenção de crédito rural?",
        category="MCR",
        reference_answer="Para obtenção de crédito rural são necessários documentos pessoais, comprovante de atividade rural, declaração de aptidão ao PRONAF (quando aplicável) e outros conforme a modalidade.",
        keywords=["documentos", "exigências", "comprovante", "declaração"],
    ),
    BenchmarkQuestion(
        question_id="MCR_006",
        question="Quais são os requisitos para uma instituição financeira obter autorização para operar em crédito rural?",
        category="MCR",
        reference_answer="A instituição deve comprovar a existência de setor especializado (carteira de crédito rural), difundir normas básicas, manter assessoramento técnico, indicar previsão de recursos livres e designar responsável pela área de crédito rural.",
        keywords=["carteira", "autorização", "setor especializado", "assessoramento", "normas"],
    ),

    # ── SCR - Sistema de Informações de Crédito ───────────────────────────────
    BenchmarkQuestion(
        question_id="SCR_001",
        question="O que é o Sistema de Informações de Crédito (SCR)?",
        category="SCR",
        reference_answer="O SCR é um sistema do Banco Central do Brasil que registra informações sobre operações de crédito, incluindo dívidas e responsabilidades de pessoas físicas e jurídicas junto ao sistema financeiro.",
        keywords=["SCR", "Sistema", "Banco Central", "crédito", "operações"],
    ),
    BenchmarkQuestion(
        question_id="SCR_002",
        question="Como o produtor rural pode consultar suas informações no SCR?",
        category="SCR",
        reference_answer="O produtor rural pode consultar suas informações no SCR através do site do Banco Central do Brasil, usando certificado digital ou cadastro no Gov.br.",
        keywords=["consulta", "site", "Banco Central", "certificado digital"],
    ),
    BenchmarkQuestion(
        question_id="SCR_003",
        question="Para que serve o SCR na análise de crédito do produtor rural?",
        category="SCR",
        reference_answer="O SCR é utilizado para verificar o grau real de endividamento do produtor, a estrutura de prazos das suas dívidas e o relacionamento com o sistema financeiro, além de mapear obrigações assumidas, garantias concedidas e compromissos com terceiros.",
        keywords=["endividamento", "prazos", "obrigações", "garantias", "sistema financeiro"],
    ),

    # ── IRPF - Imposto de Renda ───────────────────────────────────────────────
    BenchmarkQuestion(
        question_id="IRPF_001",
        question="Como declarar dívidas de crédito rural no Imposto de Renda Pessoa Física?",
        category="IRPF",
        reference_answer="As dívidas de crédito rural devem ser declaradas na ficha de Dívidas e Ônus Reais do IRPF, informando o credor, o valor do saldo devedor em 31/12 e o código correspondente.",
        keywords=["dívidas", "ônus reais", "IRPF", "declaração", "saldo devedor"],
    ),
    BenchmarkQuestion(
        question_id="IRPF_002",
        question="Qual o código para declarar financiamento rural no IRPF?",
        category="IRPF",
        reference_answer="Para financiamentos rurais no IRPF, deve-se verificar a tabela de códigos disponível nas instruções da Receita Federal, geralmente na ficha de Dívidas e Ônus Reais.",
        keywords=["código", "financiamento", "Receita Federal", "tabela"],
    ),
    BenchmarkQuestion(
        question_id="IRPF_003",
        question="Por que a declaração do imposto de renda é importante na análise de crédito rural?",
        category="IRPF",
        reference_answer="A declaração do IRPF ou IRPJ é um dos documentos mais relevantes para a análise de crédito rural pois permite aferir o patrimônio declarado, a renda recorrente, o endividamento declarado e a consistência com a estrutura da operação.",
        keywords=["imposto de renda", "patrimônio", "renda", "endividamento", "análise"],
    ),

    # ── AUTORIZACAO - Regras de Autorização e Agentes ────────────────────────
    BenchmarkQuestion(
        question_id="AUTORIZACAO_001",
        question="O que é o agente de crédito rural e quais serviços pode prestar?",
        category="AUTORIZACAO",
        reference_answer="O agente de crédito rural é pessoa física ou jurídica contratada pela instituição financeira para prestar serviços como preenchimento de dados cadastrais, recepção de propostas, orientação sobre normas do crédito rural, fiscalização e guarda de documentação.",
        keywords=["agente", "serviços", "cadastral", "propostas", "fiscalização", "documentação"],
    ),
    BenchmarkQuestion(
        question_id="AUTORIZACAO_002",
        question="Quem pode exercer a função de agente de crédito rural?",
        category="AUTORIZACAO",
        reference_answer="Podem ser agentes de crédito rural pessoas físicas e jurídicas de direito público ou privado, comprovadamente capacitadas técnica e operacionalmente, a juízo e sob responsabilidade da instituição financeira contratante.",
        keywords=["pessoa física", "jurídica", "público", "privado", "capacitada", "responsabilidade"],
    ),
    BenchmarkQuestion(
        question_id="AUTORIZACAO_003",
        question="Os custos do agente de crédito rural podem ser repassados ao mutuário?",
        category="AUTORIZACAO",
        reference_answer="Não. Nenhum custo relativo à contratação e às atividades do agente de crédito pode ser repassado ao mutuário do crédito rural, salvo no caso de despesas imprevistas causadas pelo próprio mutuário.",
        keywords=["custo", "mutuário", "vedado", "despesas", "repasse"],
    ),
    BenchmarkQuestion(
        question_id="AUTORIZACAO_004",
        question="Quais são as regras para captação de poupança rural por instituições do SBPE?",
        category="AUTORIZACAO",
        reference_answer="Instituições do SBPE podem captar poupança rural desde que autorizadas a operar em crédito rural. O saldo total diário de poupança rural não pode ultrapassar 10% do saldo total de depósitos de poupança verificado no dia anterior.",
        keywords=["SBPE", "poupança rural", "10%", "saldo", "autorização"],
    ),
    BenchmarkQuestion(
        question_id="AUTORIZACAO_005",
        question="Quem pode prestar assessoramento técnico em crédito rural?",
        category="AUTORIZACAO",
        reference_answer="O assessoramento técnico pode ser prestado por funcionários qualificados da própria instituição financeira, por outras pessoas físicas ou jurídicas legalmente habilitadas ou por órgãos públicos especializados. É vedado a quem exerça atividade remunerada de produção ou venda de insumos agropecuários.",
        keywords=["assessoramento", "técnico", "funcionários", "habilitadas", "vedado", "insumos"],
    ),
    BenchmarkQuestion(
        question_id="AUTORIZACAO_006",
        question="O que deve conter o pedido de autorização para operar em crédito rural?",
        category="AUTORIZACAO",
        reference_answer="O pedido deve ser protocolizado no Banco Central do Brasil, acompanhado de declaração firmada por administradores reconhecidos pelo estatuto social, de que a instituição atende as exigências estabelecidas.",
        keywords=["pedido", "autorização", "Banco Central", "declaração", "administradores", "estatuto"],
    ),
    BenchmarkQuestion(
        question_id="AUTORIZACAO_007",
        question="É possível operar crédito rural exclusivamente em crédito de comercialização sem atender aos requisitos gerais de autorização?",
        category="AUTORIZACAO",
        reference_answer="Sim. As exigências gerais de autorização podem ser dispensadas para instituições que desejarem operar exclusivamente em créditos de comercialização concedidos mediante negociação de títulos oriundos da venda de produção comprovadamente própria de produtores rurais e suas cooperativas.",
        keywords=["dispensadas", "comercialização", "exclusivamente", "títulos", "cooperativas"],
    ),

    # ── FUNCAFE - Fundo de Defesa da Economia Cafeeira ────────────────────────
    BenchmarkQuestion(
        question_id="FUNCAFE_001",
        question="O que é o Funcafé e quais linhas de crédito oferece?",
        category="FUNCAFE",
        reference_answer="O Funcafé (Fundo de Defesa da Economia Cafeeira) é um fundo criado para apoiar o setor cafeeiro brasileiro, oferecendo linhas específicas de crédito rural, incluindo crédito de custeio, crédito de comercialização e crédito para capital de giro para indústrias de café.",
        keywords=["Funcafé", "fundo", "café", "custeio", "comercialização", "capital de giro"],
    ),
    BenchmarkQuestion(
        question_id="FUNCAFE_002",
        question="Quem são os beneficiários do Crédito de Custeio do Funcafé?",
        category="FUNCAFE",
        reference_answer="Os beneficiários do Crédito de Custeio do Funcafé são os cafeicultores e suas cooperativas de produção agropecuária.",
        keywords=["cafeicultor", "cooperativa", "produção agropecuária", "beneficiários"],
    ),
    BenchmarkQuestion(
        question_id="FUNCAFE_003",
        question="Quais itens são financiáveis pelo Crédito de Custeio do Funcafé para café?",
        category="FUNCAFE",
        reference_answer="São financiáveis tratos culturais, colheita das lavouras, aquisição de insumos, mão de obra, operações com máquinas e equipamentos, transporte para o terreiro, secagem, assistência técnica, prêmio do seguro rural e adicional do Proagro, além de aquisição antecipada de insumos.",
        keywords=["tratos culturais", "colheita", "insumos", "máquinas", "secagem", "Proagro"],
    ),
    BenchmarkQuestion(
        question_id="FUNCAFE_004",
        question="Qual o prazo de reembolso do crédito de custeio do Funcafé?",
        category="FUNCAFE",
        reference_answer="O reembolso é feito em parcela única, até 60 dias corridos contados da data para término da colheita constante do contrato de crédito.",
        keywords=["reembolso", "parcela única", "60 dias", "colheita", "vencimento"],
    ),
    BenchmarkQuestion(
        question_id="FUNCAFE_005",
        question="Em quais condições o crédito de custeio do Funcafé pode ser convertido em crédito de comercialização?",
        category="FUNCAFE",
        reference_answer="A conversão pode ocorrer mediante solicitação do mutuário antes do vencimento da operação, desde que comprovado o armazenamento do produto em armazém cadastrado pela Conab e substituída a garantia do custeio por penhor em sacas de café.",
        keywords=["conversão", "comercialização", "Conab", "armazém", "penhor", "sacas"],
    ),
    BenchmarkQuestion(
        question_id="FUNCAFE_006",
        question="Qual é o limite percentual de renegociação das parcelas de custeio do Funcafé?",
        category="FUNCAFE",
        reference_answer="O limite é de 8% do valor das parcelas com vencimento no respectivo ano, em cada instituição financeira. Cada operação de crédito de custeio pode ser beneficiada com apenas 1 (uma) renegociação.",
        keywords=["8%", "renegociação", "limite", "uma renegociação", "parcelas"],
    ),
    BenchmarkQuestion(
        question_id="FUNCAFE_007",
        question="O que é o Crédito de Comercialização do Funcafé?",
        category="FUNCAFE",
        reference_answer="O Crédito de Comercialização do Funcafé visa conceder ao cafeicultor e suas cooperativas recursos financeiros equivalentes à quantidade de produto armazenado, permitindo a venda futura em melhores condições de mercado.",
        keywords=["comercialização", "Funcafé", "armazenado", "venda futura", "mercado"],
    ),
    BenchmarkQuestion(
        question_id="FUNCAFE_008",
        question="Quais são as garantias exigidas no Crédito de Comercialização do Funcafé?",
        category="FUNCAFE",
        reference_answer="A garantia é o penhor do Certificado de Depósito Agropecuário (CDA) ou Warrant Agropecuário (WA), ou do recibo de depósito representativo do café financiado, podendo ser exigidas garantias adicionais.",
        keywords=["penhor", "CDA", "WA", "Warrant", "recibo", "garantias adicionais"],
    ),
    BenchmarkQuestion(
        question_id="FUNCAFE_009",
        question="Qual é o prazo de reembolso do Crédito de Comercialização do Funcafé?",
        category="FUNCAFE",
        reference_answer="O reembolso é feito em duas parcelas: a primeira com vencimento em até 180 dias da contratação, no valor mínimo de 50% do crédito; a segunda em até 180 dias após o vencimento da primeira parcela.",
        keywords=["duas parcelas", "180 dias", "50%", "primeira", "segunda"],
    ),
    BenchmarkQuestion(
        question_id="FUNCAFE_010",
        question="Onde deve ser depositado o café objeto do crédito de comercialização do Funcafé?",
        category="FUNCAFE",
        reference_answer="O café deve ser depositado em armazém cadastrado pela Conab, em quantidade proporcional ao saldo devedor do financiamento, em sacaria nova de juta com 60,5 kg brutos ou, a critério da instituição financeira, em sacaria de primeira viagem ou big bags.",
        keywords=["Conab", "armazém", "sacaria", "juta", "60,5 kg", "big bags"],
    ),
    BenchmarkQuestion(
        question_id="FUNCAFE_011",
        question="Quem são os beneficiários do Crédito para Capital de Giro do Funcafé?",
        category="FUNCAFE",
        reference_answer="São beneficiários as indústrias de café solúvel, as indústrias de torrefação de café e as cooperativas de produção.",
        keywords=["café solúvel", "torrefação", "cooperativas", "indústrias", "beneficiários"],
    ),
    BenchmarkQuestion(
        question_id="FUNCAFE_012",
        question="Qual o prazo de reembolso do Crédito para Capital de Giro do Funcafé?",
        category="FUNCAFE",
        reference_answer="O reembolso é feito em até 24 meses a partir da data de contratação, em parcelas iguais com periodicidade anual ou semestral.",
        keywords=["24 meses", "parcelas", "anual", "semestral", "reembolso"],
    ),

    # ── ANALISE - Análise de Crédito Rural ────────────────────────────────────
    BenchmarkQuestion(
        question_id="ANALISE_001",
        question="O que são os 5Cs do crédito?",
        category="ANALISE",
        reference_answer="Os 5Cs do crédito são os cinco fatores utilizados para avaliar o risco de uma operação de crédito: Caráter, Capacidade, Capital, Condições e Colateral (garantias).",
        keywords=["5Cs", "Caráter", "Capacidade", "Capital", "Condições", "Colateral"],
    ),
    BenchmarkQuestion(
        question_id="ANALISE_002",
        question="O que representa o 'Caráter' na análise dos 5Cs do crédito?",
        category="ANALISE",
        reference_answer="O Caráter representa a disposição e o histórico do tomador de pagar suas dívidas, avaliado por meio de consultas ao SCR, referências comerciais e histórico de pagamento.",
        keywords=["Caráter", "disposição", "histórico", "SCR", "referências"],
    ),
    BenchmarkQuestion(
        question_id="ANALISE_003",
        question="O que representa a 'Capacidade' na análise dos 5Cs do crédito?",
        category="ANALISE",
        reference_answer="A Capacidade mede a habilidade do tomador de gerar renda suficiente para honrar os compromissos financeiros, avaliada pela análise de fluxo de caixa, renda e produtividade.",
        keywords=["Capacidade", "renda", "fluxo de caixa", "produtividade", "compromissos"],
    ),
    BenchmarkQuestion(
        question_id="ANALISE_004",
        question="O que representa o 'Capital' na análise dos 5Cs do crédito?",
        category="ANALISE",
        reference_answer="O Capital representa o patrimônio do tomador, incluindo terras, máquinas, imóveis e outros bens, que servem como base de sustentação da operação e indicam a solidez financeira.",
        keywords=["Capital", "patrimônio", "terras", "máquinas", "bens", "solidez"],
    ),
    BenchmarkQuestion(
        question_id="ANALISE_005",
        question="O que é a análise patrimonial do produtor rural?",
        category="ANALISE",
        reference_answer="A análise patrimonial avalia a base de ativos do produtor rural, incluindo terras, máquinas e equipamentos, com o objetivo de medir sua capacidade de absorver choques adversos e seu grau de independência financeira.",
        keywords=["patrimonial", "ativos", "terras", "máquinas", "independência financeira", "choques"],
    ),
    BenchmarkQuestion(
        question_id="ANALISE_006",
        question="Quais são os principais documentos para análise de crédito rural?",
        category="ANALISE",
        reference_answer="Os principais documentos são a declaração do imposto de renda (IRPF ou IRPJ), o SCR/SISBACEN para verificar o endividamento, as CPRs emitidas e recebidas, certidões de regularidade fundiária e cadastro rural.",
        keywords=["imposto de renda", "SCR", "CPR", "regularidade fundiária", "documentos"],
    ),
    BenchmarkQuestion(
        question_id="ANALISE_007",
        question="O que é o CAR (Cadastro Ambiental Rural) e por que é importante no crédito rural?",
        category="ANALISE",
        reference_answer="O CAR é um registro eletrônico obrigatório para imóveis rurais com informações sobre a situação ambiental da propriedade. É importante no crédito rural pois irregularidades podem inviabilizar garantias, atrasar operações e gerar risco jurídico.",
        keywords=["CAR", "ambiental", "registro", "propriedade", "garantias", "risco jurídico"],
    ),
    BenchmarkQuestion(
        question_id="ANALISE_008",
        question="O que é o DSCR e para que serve na análise de crédito agro?",
        category="ANALISE",
        reference_answer="O DSCR (Debt Service Coverage Ratio) é um indicador financeiro que mede a capacidade do produtor ou empresa de pagar suas dívidas com a renda gerada. É utilizado por bancos e plataformas de crédito para avaliar o risco da operação.",
        keywords=["DSCR", "indicador", "dívidas", "renda", "risco", "bancos"],
    ),
    BenchmarkQuestion(
        question_id="ANALISE_009",
        question="O que é a ficha de cadastro do produtor rural?",
        category="ANALISE",
        reference_answer="A ficha de cadastro é um instrumento estruturado utilizado para reunir, organizar e padronizar as informações essenciais sobre o produtor rural no processo de análise de crédito, incluindo identificação, estrutura jurídica e dados da produção.",
        keywords=["ficha", "cadastro", "informações", "produtor", "análise", "identificação"],
    ),
    BenchmarkQuestion(
        question_id="ANALISE_010",
        question="Como funciona a análise de endividamento do produtor rural?",
        category="ANALISE",
        reference_answer="A análise de endividamento mede o quanto a operação é financiada com capital de terceiros. Um indicador utilizado é a exposição em R$/ha, com parâmetro de referência de R$ 3.000/ha, acima do qual a situação merece análise detalhada.",
        keywords=["endividamento", "capital de terceiros", "R$/ha", "exposição", "análise"],
    ),

    # ── INSTRUMENTOS - Instrumentos de Crédito ────────────────────────────────
    BenchmarkQuestion(
        question_id="INSTRUMENTOS_001",
        question="O que é a CPR (Cédula de Produto Rural)?",
        category="INSTRUMENTOS",
        reference_answer="A CPR é um título de crédito criado pela Lei nº 8.929/1994 para viabilizar o financiamento da produção agropecuária. Funciona como um compromisso formal assumido pelo produtor rural ou cooperativa de entrega futura de produto ou pagamento financeiro.",
        keywords=["CPR", "Cédula de Produto Rural", "Lei 8.929", "título de crédito", "financiamento"],
    ),
    BenchmarkQuestion(
        question_id="INSTRUMENTOS_002",
        question="Qual a diferença entre CPR física e CPR financeira?",
        category="INSTRUMENTOS",
        reference_answer="A CPR física é um compromisso de entrega futura de produto físico. A CPR financeira é uma confissão de dívida líquida, certa e exigível, independentemente da entrega do produto, ou seja, o produtor se compromete a pagar em dinheiro.",
        keywords=["CPR física", "CPR financeira", "entrega", "dinheiro", "dívida", "produto"],
    ),
    BenchmarkQuestion(
        question_id="INSTRUMENTOS_003",
        question="O que é o contrato de crédito no agronegócio?",
        category="INSTRUMENTOS",
        reference_answer="O contrato de crédito é o instrumento jurídico central que formaliza a concessão de recursos financeiros, bens ou insumos a um tomador, com condições previamente acordadas como valor, finalidade, prazo, juros e garantias.",
        keywords=["contrato", "instrumento jurídico", "recursos", "finalidade", "prazo", "juros"],
    ),
    BenchmarkQuestion(
        question_id="INSTRUMENTOS_004",
        question="O que é o CDA/WA (Certificado de Depósito Agropecuário e Warrant Agropecuário)?",
        category="INSTRUMENTOS",
        reference_answer="O CDA é um certificado que representa a propriedade de produtos agropecuários depositados em armazém. O WA (Warrant Agropecuário) permite usar o produto depositado como garantia de operações de crédito.",
        keywords=["CDA", "WA", "Warrant", "armazém", "depósito", "garantia", "produto"],
    ),
    BenchmarkQuestion(
        question_id="INSTRUMENTOS_005",
        question="O que é a CERC e qual sua função no crédito rural?",
        category="INSTRUMENTOS",
        reference_answer="A CERC (Central de Recebíveis) é especializada no registro de títulos de crédito com garantias, incluindo CPRs. Tem forte integração com plataformas digitais de crédito e suporta cessão de crédito, vinculação de garantias e rastreabilidade.",
        keywords=["CERC", "recebíveis", "registro", "CPR", "garantias", "rastreabilidade"],
    ),

    # ── GARANTIAS - Garantias no Crédito Rural ────────────────────────────────
    BenchmarkQuestion(
        question_id="GARANTIAS_001",
        question="Quais são os tipos de garantias aceitas no crédito rural?",
        category="GARANTIAS",
        reference_answer="As garantias no crédito rural podem ser reais (penhor agrícola, hipoteca, alienação fiduciária) ou pessoais (aval). A escolha depende do tipo de operação e do bem disponível.",
        keywords=["penhor", "hipoteca", "alienação fiduciária", "aval", "real", "pessoal"],
    ),
    BenchmarkQuestion(
        question_id="GARANTIAS_002",
        question="Quais são as funções das garantias nos contratos de crédito rural?",
        category="GARANTIAS",
        reference_answer="As garantias exercem cinco funções: redução do risco da operação, incentivo à adimplência do tomador, proteção do credor em caso de inadimplemento, sinalização do comprometimento do tomador e sinalização ao mercado da qualidade do contrato.",
        keywords=["funções", "risco", "adimplência", "proteção", "sinalização", "mercado"],
    ),
    BenchmarkQuestion(
        question_id="GARANTIAS_003",
        question="O que é o penhor agrícola e como é utilizado no crédito rural?",
        category="GARANTIAS",
        reference_answer="O penhor agrícola é uma garantia real em que bens vinculados à atividade agropecuária, como sacas de café, grãos ou animais, são dados em garantia de uma operação de crédito, permanecendo em posse do devedor.",
        keywords=["penhor", "agrícola", "bens", "garantia real", "posse", "devedor"],
    ),
    BenchmarkQuestion(
        question_id="GARANTIAS_004",
        question="O que é a alienação fiduciária de grãos no crédito rural?",
        category="GARANTIAS",
        reference_answer="A alienação fiduciária de grãos transfere a propriedade fiduciária do produto ao credor até o pagamento da dívida. É mais forte que o penhor e tem execução extrajudicial facilitada.",
        keywords=["alienação fiduciária", "grãos", "propriedade", "credor", "extrajudicial", "execução"],
    ),
    BenchmarkQuestion(
        question_id="GARANTIAS_005",
        question="Por que é difícil utilizar a mesma propriedade rural como garantia em múltiplas operações de crédito?",
        category="GARANTIAS",
        reference_answer="Porque quase toda propriedade rural de porte médio ou grande já está comprometida com garantias de operações de longo prazo, como financiamentos de custeio via PRONAF ou PRONAMP e crédito bancário de investimento.",
        keywords=["propriedade", "comprometida", "operações", "longo prazo", "PRONAF", "PRONAMP"],
    ),
    BenchmarkQuestion(
        question_id="GARANTIAS_006",
        question="O que é o aval e como funciona como garantia no crédito rural?",
        category="GARANTIAS",
        reference_answer="O aval é uma garantia pessoal em que um terceiro (avalista) se compromete a pagar a dívida caso o devedor principal não o faça, assumindo responsabilidade direta e solidária pela obrigação.",
        keywords=["aval", "avalista", "garantia pessoal", "responsabilidade", "solidária", "devedor"],
    ),

    # ── GERAL - Perguntas Gerais ──────────────────────────────────────────────
    BenchmarkQuestion(
        question_id="GERAL_001",
        question="Qual a diferença entre crédito de custeio e crédito de investimento rural?",
        category="GERAL",
        reference_answer="O crédito de custeio financia despesas do ciclo produtivo (sementes, fertilizantes, defensivos), enquanto o crédito de investimento financia bens de capital e infraestrutura de longa duração.",
        keywords=["custeio", "investimento", "ciclo produtivo", "capital", "infraestrutura"],
    ),
    BenchmarkQuestion(
        question_id="GERAL_002",
        question="O que é o Plano Safra e como ele influencia o crédito rural?",
        category="GERAL",
        reference_answer="O Plano Safra é o conjunto de políticas governamentais que define as condições de crédito rural para cada ano agrícola, incluindo volume de recursos, taxas de juros e programas de financiamento.",
        keywords=["Plano Safra", "políticas", "recursos", "taxas", "programa"],
    ),
    BenchmarkQuestion(
        question_id="GERAL_003",
        question="O que são garantias exigidas no crédito rural?",
        category="GERAL",
        reference_answer="As garantias no crédito rural podem incluir penhor agrícola, hipoteca, alienação fiduciária, aval, seguro rural e outras formas previstas na legislação.",
        keywords=["garantias", "penhor", "hipoteca", "aval", "seguro"],
    ),
    BenchmarkQuestion(
        question_id="GERAL_004",
        question="O que é o crédito de comercialização rural e qual sua função?",
        category="GERAL",
        reference_answer="O crédito de comercialização é uma modalidade de crédito rural que permite ao produtor armazenar sua produção aguardando melhores condições de mercado, financiando as despesas da fase pós-colheita, inclusive estocagem.",
        keywords=["comercialização", "armazenar", "mercado", "pós-colheita", "estocagem"],
    ),
    BenchmarkQuestion(
        question_id="GERAL_005",
        question="O que é o Moderfrota e quem pode acessá-lo?",
        category="GERAL",
        reference_answer="O Moderfrota (Programa de Modernização da Frota de Tratores Agrícolas e Implementos Associados) é uma linha de crédito para aquisição de máquinas agrícolas destinada a produtores rurais com receita operacional bruta anual de até R$ 45 milhões.",
        keywords=["Moderfrota", "máquinas", "tratores", "implementos", "R$ 45 milhões"],
    ),
    BenchmarkQuestion(
        question_id="GERAL_006",
        question="O que é o Pronaf Mais Alimentos?",
        category="GERAL",
        reference_answer="O Pronaf Mais Alimentos é uma linha de crédito do PRONAF que visa financiar investimentos em máquinas, equipamentos e tecnologias para a produção de alimentos na agricultura familiar, com o objetivo de modernizar a infraestrutura das propriedades.",
        keywords=["Pronaf Mais Alimentos", "máquinas", "equipamentos", "agricultura familiar", "alimentos"],
    ),
    BenchmarkQuestion(
        question_id="GERAL_007",
        question="O que são recuperações judiciais (RJ) no agronegócio e qual seu impacto no crédito?",
        category="GERAL",
        reference_answer="As recuperações judiciais no agro são processos de reestruturação de dívidas de empresas agropecuárias em dificuldade financeira. Representam um alerta para o ecossistema de crédito rural, evidenciando fragilidade de modelos alavancados e necessidade de melhores práticas de originação.",
        keywords=["recuperação judicial", "agro", "dívidas", "reestruturação", "inadimplência"],
    ),
    BenchmarkQuestion(
        question_id="GERAL_008",
        question="O que é o Proagro e como funciona no crédito rural?",
        category="GERAL",
        reference_answer="O Proagro (Programa de Garantia da Atividade Agropecuária) é um programa do Banco Central que garante ao produtor o pagamento do saldo devedor em operações de custeio em caso de frustração de safra por fatores climáticos ou biológicos.",
        keywords=["Proagro", "garantia", "safra", "frustração", "Banco Central", "custeio"],
    ),
    BenchmarkQuestion(
        question_id="GERAL_009",
        question="Qual a diferença entre penhor e hipoteca no crédito rural?",
        category="GERAL",
        reference_answer="O penhor recai sobre bens móveis (safra, máquinas, animais) e o bem permanece em posse do devedor. A hipoteca recai sobre bens imóveis (terras, benfeitorias), também mantendo a posse com o devedor, mas exigindo registro em cartório.",
        keywords=["penhor", "hipoteca", "bens móveis", "imóveis", "posse", "cartório"],
    ),
    BenchmarkQuestion(
        question_id="GERAL_010",
        question="O que é o Proirriga e qual sua finalidade?",
        category="GERAL",
        reference_answer="O Proirriga (Programa de Financiamento à Agricultura Irrigada) é uma linha de crédito para financiamento de sistemas de irrigação. Financia obras civis, aquisição de equipamentos e projetos técnicos para produtores rurais, cooperativas e cerealistas.",
        keywords=["Proirriga", "irrigação", "obras civis", "equipamentos", "projetos"],
    ),
    BenchmarkQuestion(
        question_id="GERAL_011",
        question="O que é o Pronamp e como se diferencia do PRONAF?",
        category="GERAL",
        reference_answer="O Pronamp (Programa Nacional de Apoio ao Médio Produtor Rural) é destinado a produtores rurais de médio porte, com renda bruta superior ao limite do PRONAF. Oferece condições diferenciadas, mas com taxas e prazos distintos do PRONAF, que é voltado à agricultura familiar.",
        keywords=["Pronamp", "médio produtor", "PRONAF", "renda", "condições diferenciadas"],
    ),
    BenchmarkQuestion(
        question_id="GERAL_012",
        question="O que é a poupança rural e qual sua relação com o crédito rural?",
        category="GERAL",
        reference_answer="A poupança rural é uma modalidade de depósito de poupança cujos recursos têm direcionamento obrigatório para operações de crédito rural. É regulamentada pelo Banco Central e pode ser captada por instituições autorizadas a operar em crédito rural.",
        keywords=["poupança rural", "depósito", "direcionamento", "crédito rural", "Banco Central"],
    ),
    BenchmarkQuestion(
        question_id="GERAL_013",
        question="O que é o crédito de capital de giro para empresas no agronegócio?",
        category="GERAL",
        reference_answer="O crédito de capital de giro para PJ no agronegócio financia a operação corrente da empresa, como estoques e despesas operacionais. Difere do crédito ao produtor por focar na liquidez empresarial, sendo avaliado por indicadores como DSCR e Working Capital.",
        keywords=["capital de giro", "PJ", "liquidez", "estoques", "DSCR", "Working Capital"],
    ),
]


def get_questions_by_category(category: str) -> list[BenchmarkQuestion]:
    """Filtra perguntas por categoria."""
    return [q for q in BENCHMARK_QUESTIONS if q.category == category]


def get_all_questions() -> list[BenchmarkQuestion]:
    return BENCHMARK_QUESTIONS


def get_categories() -> list[str]:
    """Retorna lista de categorias únicas no benchmark."""
    return sorted(set(q.category for q in BENCHMARK_QUESTIONS))


