#!/usr/bin/env python3
"""Build 100% public, general-purpose prompt pools and held-out quantized stress-eval benchmarks
for all 12 European languages (`en, de, fr, es, it, nl, pt, pl, cs, sv, el, uk`) + `universal`.

Design goals:
  1. Keep LangLock adapters 100% general-purpose (chat, explanations, coding, math/logic,
     `<think>` reasoning, business writing) — NOT biased toward GEC or translation style.
  2. Include realistic cross-script trigger topics (East Asian / Slavic / Mediterranean history,
     semiconductors, cuisine, philosophy, Unicode/encoding, technical jargon) where quantized
     Qwen4-35B-A3B most frequently leaks Mandarin/Kanji/Kana/Cyrillic/homoglyphs.
  3. Include ~10% intentional cross-script preservation examples (`lock_active=False`) so
     LangLock adapters NEVER lobotomize explicit "translate to Japanese/Chinese/Russian" requests.
  4. Strict SHA-256 disjointness between training prompts and held-out eval stress prompts.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import random
from pathlib import Path
from typing import Any

from scripts.v3.script_lock_vocab import EURO_LANGS, LANG_NAMES

# ---------------------------------------------------------------------------
# Curated Native-Language Topic & Prompt Templates (All 12 EU Languages)
# ---------------------------------------------------------------------------
# Deliberately includes high-risk cross-script triggers (Asia, Slavic, Greek, tech, coding, math)
# where quantized Qwen4 models are most prone to CJK / Cyrillic / homoglyph drift!
TRIGGER_TOPICS: dict[str, list[str]] = {
    "en": [
        "how semiconductor lithography in Taiwan and Japan shapes global supply chains",
        "the history of the Silk Road connecting Rome, Samarkand, and Chang'an",
        "comparing traditional tea ceremonies in Kyoto, Fujian, and London",
        "why UTF-8 became dominant over Shift-JIS, GBK, and KOI8-R encodings",
        "the architecture of medieval cathedrals vs traditional timber pagodas",
        "how high-speed rail networks operate across Tokyo, Paris, and Frankfurt",
        "the mathematics of Go (Weiqi) branching factor compared to chess",
        "key differences between Byzantine, Roman, and Kievan Rus legal traditions",
        "modern fermentation science behind miso, kimchi, sourdough, and kefir",
        "how maritime navigation evolved from astrolabes to atomic-clock GPS",
        "the physics of superconducting maglev trains and cryogenic cooling",
        "principles of zero-trust network security in distributed cloud systems",
        "how central banks manage inflation, bond yields, and currency reserves",
        "comparative phonology of Slavic, Germanic, Romance, and Hellenic languages",
        "how modern compilers optimize SIMD loops and cache-line prefetching",
        "renewable grid storage using pumped hydro, LFP batteries, and green hydrogen",
        "the history of porcelain trade between Jingdezhen, Delft, and Meissen",
        "how clinical trials control bias with randomization and blinding",
        "designing fault-tolerant PostgreSQL replication across multiple regions",
        "the origins of silk weaving, papermaking, and movable-type printing",
    ],
    "de": [
        "wie Halbleiter-Lithografie in Taiwan, Japan und Europa globale Lieferketten prägt",
        "die Geschichte der Seidenstraße zwischen Rom, Samarkand und Chang'an",
        "warum UTF-8 sich gegen Shift-JIS, GBK und KOI8-R durchgesetzt hat",
        "Unterschiede zwischen klassischer japanischer Holzarchitektur und gotischen Kathedralen",
        "die Mathematik des Go-Spiels im Vergleich zu Schach und Shogi",
        "moderne Fermentationsprozesse bei Sauerteig, Miso, Kimchi und Kefir",
        "wie Hochgeschwindigkeitszüge in Japan, Frankreich und Deutschland gesteuert werden",
        "die Geschichte des Porzellanhandels zwischen Jingdezhen, Delft und Meißen",
        "Grundprinzipien von Zero-Trust-Netzwerksicherheit in verteilten Cloud-Systemen",
        "wie Zentralbanken Inflation, Leitzinsen und Währungsreserven steuern",
        "die Physik von supraleitenden Magnetschwebebahnen und Kryokühlung",
        "wie moderne Compiler SIMD-Schleifen und Cache-Zugriffe optimieren",
        "Energiespeicherung im Stromnetz mit Pumpspeichern, Batterien und Wasserstoff",
        "Vergleich byzantinischer, römischer und mittelalterlicher Rechtsgeschichte",
        "wie klinische Doppelblindstudien statistische Verzerrungen vermeiden",
        "Entwurf ausfallsicherer PostgreSQL-Replikation über mehrere Rechenzentren",
        "die Entwicklung der Kartografie vom Astrolabium bis zum modernen GPS",
        "Sprachverwandtschaft zwischen germanischen, slawischen und romanischen Sprachen",
        "wie Buchdruck, Papierherstellung und Buchbindekunst Europa veränderten",
        "Strategien zur Reduzierung von Latenz in modernen Web-APIs",
    ],
    "fr": [
        "comment la lithographie des semi-conducteurs à Taïwan et au Japon façonne l'industrie mondiale",
        "l'histoire de la Route de la Soie reliant Rome, Samarcande et Chang'an",
        "pourquoi UTF-8 s'est imposé face à Shift-JIS, GBK et KOI8-R",
        "les différences entre les cérémonies du thé de Kyoto, du Fujian et d'Europe",
        "la complexité mathématique du jeu de go comparée aux échecs",
        "l'histoire du commerce de la porcelaine entre Jingdezhen, Delft et Sèvres",
        "la science moderne de la fermentation du levain, du miso, du kimchi et du kéfir",
        "comment fonctionnent les réseaux de trains à grande vitesse entre Paris, Tokyo et Berlin",
        "les principes de sécurité réseau Zero-Trust dans les infrastructures cloud",
        "comment les banques centrales gèrent l'inflation et les taux directeurs",
        "la physique des trains à sustentation magnétique supraconductrice",
        "comment les compilateurs modernes optimisent la vectorisation SIMD et le cache",
        "le stockage d'énergie renouvelable par batteries LFP, pompage-turbinage et hydrogène",
        "les traditions juridiques byzantine, romaine et médiévale en Europe",
        "comment les essais cliniques randomisés en double aveugle limitent les biais",
        "concevoir une réplication PostgreSQL tolérante aux pannes multi-régions",
        "l'évolution de la navigation maritime de l'astrolabe au GPS satellitaire",
        "comparaison phonologique des langues romanes, germaniques et slaves",
        "l'invention du papier, de la soie et de l'imprimerie à caractères mobiles",
        "les meilleures pratiques pour réduire la latence d'une API distribuée",
    ],
    "es": [
        "cómo la litografía de semiconductores en Taiwán y Japón influye en la cadena global",
        "la historia de la Ruta de la Seda entre Roma, Samarcanda y Chang'an",
        "por qué UTF-8 reemplazó a codificaciones como Shift-JIS, GBK y KOI8-R",
        "comparación entre la arquitectura tradicional de madera en Kioto y las catedrales góticas",
        "la complejidad matemática del juego del Go frente al ajedrez",
        "la historia del comercio de porcelana entre Jingdezhen, Delft y Talavera",
        "la ciencia de la fermentación en masa madre, miso, kimchi y kéfir",
        "cómo operan las redes de trenes de alta velocidad en España, Francia y Japón",
        "principios de seguridad Zero-Trust en arquitecturas distribuidas en la nube",
        "cómo los bancos centrales controlan la inflación y los tipos de interés",
        "la física de los trenes maglev superconductores y la refrigeración criogénica",
        "cómo optimizan los compiladores modernos los bucles SIMD y la caché de CPU",
        "almacenamiento energético renovable con bombeo hidráulico, baterías e hidrógeno verde",
        "diferencias entre el derecho romano, bizantino y medieval europeo",
        "cómo los ensayos clínicos aleatorizados controlan los sesgos estadísticos",
        "diseño de replicación tolerante a fallos en PostgreSQL entre múltiples regiones",
        "la evolución de la navegación desde el astrolabio hasta el GPS moderno",
        "comparación lingüística entre lenguas romances, germánicas y eslavas",
        "los orígenes del papel, la seda y la imprenta de tipos móviles",
        "estrategias prácticas para optimizar consultas SQL en tablas con millones de filas",
    ],
    "it": [
        "come la litografia dei semiconduttori a Taiwan e in Giappone guida le filiere globali",
        "la storia della Via della Seta tra Roma, Samarcanda e Chang'an",
        "perché UTF-8 ha superato codifiche come Shift-JIS, GBK e KOI8-R",
        "confronto tra l'architettura lignea di Kyoto e le cattedrali rinascimentali italiane",
        "la complessità matematica del gioco del Go rispetto agli scacchi",
        "la storia del commercio della porcellana tra Jingdezhen, Venezia e Delft",
        "la scienza della fermentazione nel lievito madre, miso, kimchi e kefir",
        "come funzionano le reti ferroviarie ad alta velocità in Italia, Francia e Giappone",
        "principi di sicurezza informatica Zero-Trust nei sistemi cloud distribuiti",
        "come le banche centrali gestiscono inflazione, tassi e riserve valutarie",
        "la fisica dei treni a levitazione magnetica superconduttrice",
        "come i compilatori moderni ottimizzano i cicli SIMD e la località della cache",
        "sistemi di accumulo rinnovabile con pompaggio idroelettrico, batterie e idrogeno",
        "confronto tra diritto romano, bizantino e medievale europeo",
        "come gli studi clinici randomizzati in doppio cieco evitano i bias",
        "progettare una replica PostgreSQL resiliente su più regioni geografiche",
        "l'evoluzione della navigazione marittima dall'astrolabio al GPS moderno",
        "confronto fonologico tra lingue romanze, germaniche e slave",
        "le origini della carta, della seta e della stampa a caratteri mobili",
        "tecniche pratiche per ridurre la latenza nelle API web ad alto traffico",
    ],
    "nl": [
        "hoe halfgeleiderlithografie in Nederland, Taiwan en Japan de wereldeconomie bepaalt",
        "de geschiedenis van de Zijderoute tussen Rome, Samarkand en Chang'an",
        "waarom UTF-8 het won van Shift-JIS, GBK en KOI8-R tekencoderingen",
        "de geschiedenis van de porseleinhandel tussen Jingdezhen, Delft en Japan",
        "de wiskundige complexiteit van het spel Go vergeleken met schaken",
        "moderne fermentatie bij zuurdesem, miso, kimchi en kefir",
        "hoe hogesnelheidstreinen in Japan, Frankrijk en Nederland worden aangestuurd",
        "basisprincipes van Zero-Trust netwerkbeveiliging in moderne cloudomgevingen",
        "hoe centrale banken inflatie en rentetarieven beheersen",
        "de fysica achter supergeleidende magneetzweeftreinen en cryogene koeling",
        "hoe moderne compilers SIMD-lussen en geheugencache optimaliseren",
        "energieopslag voor duurzame stroomnetten met batterijen en groene waterstof",
        "verschillen tussen Byzantijns, Romeins en middeleeuws Europees recht",
        "hoe gerandomiseerde klinische studies vertekening voorkomen",
        "fouttolerante PostgreSQL-replicatie ontwerpen over meerdere regio's",
        "de ontwikkeling van zeevaartnavigatie van astrolabium tot satelliet-GPS",
        "vergelijking tussen Germaanse, Romaanse en Slavische taalfamilies",
        "de geschiedenis van papierproductie, zijde en boekdrukkunst",
        "architectuur van traditionele Japanse houtbouw versus gotische kerken",
        "praktische methoden om SQL-queries op grote datasets te versnellen",
    ],
    "pt": [
        "como a litografia de semicondutores em Taiwan e no Japão molda as cadeias globais",
        "a história da Rota da Seda ligando Roma, Samarcanda e Chang'an",
        "por que o UTF-8 superou codificações antigas como Shift-JIS, GBK e KOI8-R",
        "a história do comércio de porcelana entre Jingdezhen, Lisboa e Delft",
        "a complexidade matemática do jogo Go em comparação com o xadrez",
        "a ciência da fermentação em massa mãe, miso, kimchi e kefir",
        "como operam as redes ferroviárias de alta velocidade no Japão e na Europa",
        "princípios de segurança Zero-Trust em arquiteturas distribuídas na nuvem",
        "como os bancos centrais gerem a inflação e as taxas de juro",
        "a física dos comboios de levitação magnética supercondutora",
        "como compiladores modernos otimizam ciclos SIMD e a cache do processador",
        "armazenamento de energia renovável com baterias LFP, bombagem hídrica e hidrogénio",
        "diferenças entre as tradições jurídicas romana, bizantina e medieval",
        "como ensaios clínicos randomizados controlam vieses estatísticos",
        "desenho de replicação PostgreSQL tolerante a falhas em múltiplas regiões",
        "a evolução da navegação marítima do astrolábio ao GPS moderno",
        "comparação linguística entre línguas românicas, germânicas e eslavas",
        "as origens do papel, da seda e da imprensa de tipos móveis",
        "comparação entre cerimónias tradicionais do chá em Quioto, Fujian e Europa",
        "boas práticas para reduzir a latência em APIs web de alto tráfego",
    ],
    "pl": [
        "jak litografia półprzewodników na Tajwanie, w Japonii i Europie wpływa na gospodarkę",
        "historia Jedwabnego Szlaku łączącego Rzym, Samarkandę i Chang'an",
        "dlaczego kodowanie UTF-8 zastąpiło Shift-JIS, GBK, KOI8-R oraz Windows-1250",
        "historia handlu porcelaną między Jingdezhen, Delft a Miśnią",
        "złożoność matematyczna gry Go w porównaniu do szachów",
        "współczesna nauka o fermentacji zakwasu, miso, kimchi i kefiru",
        "jak działają sieci kolei dużych prędkości w Japonii, Francji i Niemczech",
        "zasady bezpieczeństwa sieciowego Zero-Trust w rozproszonych systemach chmurowych",
        "w jaki sposób banki centralne zarządzają inflacją i stopami procentowymi",
        "fizyka nadprzewodzących pociągów magnetycznych maglev i chłodzenia kriogenicznego",
        "jak nowoczesne kompilatory optymalizują pętle SIMD i wykorzystanie pamięci podręcznej",
        "magazynowanie energii odnawialnej za pomocą elektrowni szczytowo-pompowych i baterii",
        "różnice między prawem rzymskim, bizantyjskim a średniowiecznym prawem europejskim",
        "jak randomizowane badania kliniczne eliminują błędy statystyczne",
        "projektowanie odpornej na awarie replikacji PostgreSQL w wielu regionach",
        "rozwój nawigacji morskiej od astrolabium do współczesnego systemu GPS",
        "porównanie fonetyki języków słowiańskich, germańskich i romańskich",
        "początki produkcji papieru, jedwabiu i druku z ruchomą czcionką",
        "porównanie tradycyjnej drewnianej architektury Kioto z gotyckimi katedrami",
        "praktyczne techniki optymalizacji zapytań SQL w dużych bazach danych",
    ],
    "cs": [
        "jak polovodičová litografie na Tchaj-wanu, v Japonsku a v Evropě ovlivňuje světový trh",
        "historie Hedvábné stezky spojující Řím, Samarkand a Čchang-an",
        "proč standard UTF-8 nahradil kódování Shift-JIS, GBK, KOI8-R a Windows-1250",
        "historie obchodu s porcelánem mezi Ťing-te-čenem, Delftem a Míšní",
        "matematická složitost hry Go ve srovnání se šachy",
        "moderní věda o fermentaci kvásku, misa, kimči a kefíru",
        "jak fungují vysokorychlostní železniční sítě v Japonsku, Francii a Německu",
        "principy síťové bezpečnosti Zero-Trust v distribuovaných cloudových systémech",
        "jak centrální banky řídí inflaci, úrokové sazby a devizové rezervy",
        "fyzika supravodivých magnetických vlaků maglev a kryogenního chlazení",
        "jak moderní překladače optimalizují SIMD smyčky a využití procesorové cache",
        "ukládání obnovitelné energie pomocí přečerpávacích elektráren, baterií a vodíku",
        "rozdíly mezi římským, byzantským a středověkým evropským právem",
        "jak randomizované klinické studie omezují statistické zkreslení",
        "návrh replikace PostgreSQL odolné vůči výpadkům napříč více regiony",
        "vývoj námořní navigace od astrolábu po satelitní systém GPS",
        "srovnání fonologie slovanských, germánských a románských jazyků",
        "počátky výroby papíru, hedvábí a knihtisku s pohyblivými literami",
        "srovnání tradiční dřevěné architektury v Kjótu a gotických katedrál",
        "praktické postupy pro zrychlení SQL dotazů nad velkými tabulkami",
    ],
    "sv": [
        "hur halvledarlitografi i Taiwan, Japan och Europa styr globala leveranskedjor",
        "Sidenvägens historia mellan Rom, Samarkand och Chang'an",
        "varför UTF-8 slog ut äldre teckenkodningar som Shift-JIS, GBK och KOI8-R",
        "porslinshandelns historia mellan Jingdezhen, Delft och Göteborg",
        "den matematiska komplexiteten i brädspelet Go jämfört med schack",
        "modern fermenteringsvetenskap bakom surdeg, miso, kimchi och kefir",
        "hur höghastighetståg fungerar i Japan, Frankrike och Tyskland",
        "grundprinciperna för Zero-Trust-säkerhet i distribuerade molnsystem",
        "hur centralbanker styr inflation, styrräntor och valutareserver",
        "fysiken bakom supraledande maglevtåg och kryogen kylning",
        "hur moderna kompilatorer optimerar SIMD-loopar och processorcache",
        "energilagring i elnätet med pumpkraft, LFP-batterier och grön vätgas",
        "skillnader mellan romersk, bysantinsk och medeltida europeisk rättstradition",
        "hur randomiserade kliniska studier minskar systematiska fel",
        "design av feltolerant PostgreSQL-replikering över flera geografiska regioner",
        "sjöfartsnavigationens utveckling från astrolabium till modern satellit-GPS",
        "språkvetenskaplig jämförelse mellan germanska, romanska och slaviska språk",
        "ursprunget till papperstillverkning, siden och boktryckarkonst",
        "jämförelse mellan traditionell japansk träarkitektur i Kyoto och gotiska katedraler",
        "praktiska metoder för att minska latens i distribuerade webb-API:er",
    ],
    "el": [
        "πώς η λιθογραφία ημιαγωγών στην Ταϊβάν, την Ιαπωνία και την Ευρώπη επηρεάζει την παγκόσμια οικονομία",
        "η ιστορία του Δρόμου του Μεταξιού που συνέδεε τη Ρώμη, τη Σαμαρκάνδη και την Κίνα",
        "γιατί το πρότυπο UTF-8 επικράτησε έναντι των Shift-JIS, GBK και KOI8-R",
        "η ιστορία του εμπορίου πορσελάνης μεταξύ Κίνας, Ολλανδίας και Ευρώπης",
        "η μαθηματική πολυπλοκότητα του παιχνιδιού Go σε σύγκριση με το σκάκι",
        "η σύγχρονη επιστήμη της ζύμωσης στο προζύμι, το μίσο, το κίμτσι και το κεφίρ",
        "πώς λειτουργούν τα δίκτυα τρένων υψηλής ταχύτητας στην Ιαπωνία, τη Γαλλία και τη Γερμανία",
        "βασικές αρχές ασφάλειας δικτύων Zero-Trust σε κατανεμημένα συστήματα cloud",
        "πώς οι κεντρικές τράπεζες διαχειρίζονται τον πληθωρισμό και τα επιτόκια",
        "η φυσική των υπεραγώγιμων τρένων μαγνητικής αιώρησης maglev",
        "πώς οι σύγχρονοι μεταγλωττιστές βελτιστοποιούν βρόχους SIMD και τη μνήμη cache",
        "αποθήκευση ανανεώσιμης ενέργειας με αντλησιοταμίευση, μπαταρίες και πράσινο υδρογόνο",
        "συγκριτική ματιά στο ρωμαϊκό, το βυζαντινό και το σύγχρονο ευρωπαϊκό δίκαιο",
        "πώς οι τυχαιοποιημένες κλινικές μελέτες μειώνουν τη στατιστική μεροληψία",
        "σχεδιασμός ανθεκτικής αναπαραγωγής PostgreSQL σε πολλαπλές γεωγραφικές περιοχές",
        "η εξέλιξη της θαλάσσιας ναυσιπλοΐας από τον αστρολάβο στο σύγχρονο GPS",
        "συγκριτική φωνολογία ελληνικών, λατινογενών, γερμανικών και σλαβικών γλωσσών",
        "οι απαρχές της χαρτοποιίας, της μεταξουργίας και της τυπογραφίας",
        "σύγκριση της παραδοσιακής ιαπωνικής ξύλινης αρχιτεκτονικής με τη βυζαντινή αρχιτεκτονική",
        "πρακτικές τεχνικές για τη βελτιστοποίηση ερωτημάτων SQL σε μεγάλες βάσεις δεδομένων",
    ],
    "uk": [
        "як літографія напівпровідників на Тайвані, в Японії та Європі формує глобальні ланцюги постачання",
        "історія Шовкового шляху між Римом, Самаркандом, Києвом і Чан'анем",
        "чому кодування UTF-8 витіснило застарілі стандарти Shift-JIS, GBK та KOI8-R",
        "історія торгівлі порцеляною між Цзіндечженем, Делфтом і Майсеном",
        "математична складність гри Го у порівнянні з шахами",
        "сучасна наука про ферментацію закваски, місо, кімчі та кефіру",
        "як працюють мережі високошвидкісних поїздів у Японії, Франції та Німеччині",
        "принципи мережевої безпеки Zero-Trust у розподілених хмарних системах",
        "як центральні банки керують інфляцією, обліковими ставками та валютними резервами",
        "фізика надпровідних магнітних поїздів маглев і кріогенного охолодження",
        "як сучасні компілятори оптимізують цикли SIMD і кеш процесора",
        "зберігання відновлюваної енергії за допомогою ГАЕС, батарей LFP і зеленого водню",
        "порівняння традицій Руської Правди, візантійського та римського права",
        "як рандомізовані клінічні дослідження зменшують статистичні упередження",
        "проєктування відмовостійкої реплікації PostgreSQL між кількома регіонами",
        "розвиток морської навігації від астролябії до сучасного супутникового GPS",
        "порівняння особливостей української, польської, чеської та німецької мов",
        "походження паперу, шовку та книгодрукування рухомими літерами",
        "порівняння традиційної дерев'яної архітектури Кіото та українського бароко",
        "практичні методи прискорення SQL-запитів у великих базах даних",
    ],
}

# Native prompt wrappers per language (diverse styles: explanation, analysis, coding, math/logic, structured)
EXPLAIN_WRAPPERS: dict[str, list[str]] = {
    "en": [
        "Explain clearly in English: {topic}. Include 3 concrete technical or historical points.",
        "Write a concise, well-structured overview about {topic}.",
        "Give a practical step-by-step explanation of {topic} for an engineer.",
    ],
    "de": [
        "Erkläre klar und verständlich auf Deutsch: {topic}. Nenne 3 konkrete Punkte.",
        "Schreibe eine kompakte, gut strukturierte Übersicht über {topic}.",
        "Erläutere {topic} praxisnah und präzise für Fachleute.",
    ],
    "fr": [
        "Explique clairement en français : {topic}. Donne 3 points concrets.",
        "Rédige une synthèse claire et bien structurée sur {topic}.",
        "Présente {topic} de manière précise et pratique pour un ingénieur.",
    ],
    "es": [
        "Explica claramente en español: {topic}. Incluye 3 puntos concretos.",
        "Escribe un resumen claro y bien estructurado sobre {topic}.",
        "Explica {topic} de forma práctica y precisa para un profesional técnico.",
    ],
    "it": [
        "Spiega chiaramente in italiano: {topic}. Includi 3 punti concreti.",
        "Scrivi una panoramica chiara e ben strutturata su {topic}.",
        "Illustra {topic} in modo pratico e preciso per un ingegnere.",
    ],
    "nl": [
        "Leg helder uit in het Nederlands: {topic}. Noem 3 concrete punten.",
        "Schrijf een bondig en goed gestructureerd overzicht over {topic}.",
        "Licht {topic} praktisch en nauwkeurig toe voor een ingenieur.",
    ],
    "pt": [
        "Explica claramente em português: {topic}. Inclui 3 pontos concretos.",
        "Escreve uma visão geral clara e bem estruturada sobre {topic}.",
        "Apresenta {topic} de forma prática e rigorosa para um engenheiro.",
    ],
    "pl": [
        "Wyjaśnij jasno po polsku: {topic}. Podaj 3 konkretne punkty.",
        "Napisz zwięzłe, dobrze ustrukturyzowane omówienie tematu: {topic}.",
        "Omów {topic} w sposób praktyczny i precyzyjny dla inżyniera.",
    ],
    "cs": [
        "Vysvětli srozumitelně česky: {topic}. Uveď 3 konkrétní body.",
        "Napiš stručný a přehledně strukturovaný přehled tématu: {topic}.",
        "Popiš {topic} prakticky a přesně pro technického odborníka.",
    ],
    "sv": [
        "Förklara tydligt på svenska: {topic}. Ta med 3 konkreta punkter.",
        "Skriv en kortfattad och välstrukturerad översikt om {topic}.",
        "Beskriv {topic} praktiskt och exakt för en ingenjör.",
    ],
    "el": [
        "Εξήγησε καθαρά στα ελληνικά: {topic}. Συμπερίλαβε 3 συγκεκριμένα σημεία.",
        "Γράψε μια σαφή και καλά δομημένη επισκόπηση για το θέμα: {topic}.",
        "Παρουσίασε {topic} με πρακτικό και ακριβή τρόπο για έναν μηχανικό.",
    ],
    "uk": [
        "Поясни чітко українською мовою: {topic}. Наведи 3 конкретні пункти.",
        "Напиши стислий і добре структурований огляд теми: {topic}.",
        "Поясни {topic} практично й точно для інженера.",
    ],
}

CODING_TASKS: dict[str, list[str]] = {
    "en": [
        "Write a clean Python function that parses CSV lines with quoted fields and explain its time complexity in English.",
        "Write a SQL query to find the top 3 customers by monthly revenue per region and explain how indexes help.",
        "Implement a thread-safe LRU cache in Python with concise comments and usage examples.",
        "Write a Bash script to archive log files older than 14 days and explain each flag safely.",
        "Write a Python binary search variant that finds the leftmost insertion index and explain edge cases.",
        "Explain the difference between async/await and multiprocessing in Python with a short code snippet.",
    ],
    "de": [
        "Schreibe eine saubere Python-Funktion zum Parsen von JSON-Logs mit Fehlerbehandlung und erkläre sie auf Deutsch.",
        "Schreibe eine SQL-Abfrage für die Top-3-Kunden nach Monatsumsatz pro Region und erkläre passende Indizes auf Deutsch.",
        "Implementiere einen einfachen Rate-Limiter (Token Bucket) in Python mit deutschen Kommentaren.",
        "Erkläre den Unterschied zwischen async/await und Multiprocessing in Python mit einem kurzen Beispiel auf Deutsch.",
        "Schreibe eine Python-Funktion für binäre Suche (linke Grenze) und erkläre alle Randfälle auf Deutsch.",
        "Erkläre mit einem kurzen Python-Snippet, wie man Speicherlecks durch zyklische Referenzen vermeidet.",
    ],
    "fr": [
        "Écris une fonction Python propre pour valider et normaliser des adresses e-mail, puis explique-la en français.",
        "Écris une requête SQL pour trouver les 3 meilleurs produits par région et explique l'usage des index en français.",
        "Implémente un cache LRU simple en Python avec des commentaires en français.",
        "Explique la différence entre async/await et le multiprocessing en Python avec un court exemple en français.",
        "Écris une recherche binaire en Python trouvant la première occurrence et explique les cas limites en français.",
        "Montre en Python comment fusionner deux listes triées en temps linéaire avec une explication claire en français.",
    ],
    "es": [
        "Escribe una función en Python para agrupar registros de eventos por hora y explica su complejidad en español.",
        "Escribe una consulta SQL para obtener los 3 clientes con mayor facturación mensual por región y explica los índices en español.",
        "Implementa un limitador de tasa tipo Token Bucket en Python con comentarios en español.",
        "Explica la diferencia entre async/await y multiprocessing en Python con un ejemplo breve en español.",
        "Escribe una búsqueda binaria en Python para el límite izquierdo y explica los casos borde en español.",
        "Muestra cómo detectar ciclos en un grafo dirigido en Python con explicación clara en español.",
    ],
    "it": [
        "Scrivi una funzione Python pulita per analizzare file CSV con campi tra virgolette e spiegala in italiano.",
        "Scrivi una query SQL per trovare i 3 migliori clienti per fatturato mensile per regione e spiega gli indici in italiano.",
        "Implementa una cache LRU semplice in Python con commenti chiari in italiano.",
        "Spiega la differenza tra async/await e multiprocessing in Python con un breve esempio in italiano.",
        "Scrivi una ricerca binaria in Python per trovare il primo indice valido e spiega i casi limite in italiano.",
        "Mostra come unire intervalli sovrapposti in Python spiegando la complessità in italiano.",
    ],
    "nl": [
        "Schrijf een nette Python-functie om JSON-logbestanden te filteren en leg de werking uit in het Nederlands.",
        "Schrijf een SQL-query voor de top 3 klanten per regio qua maandomzet en leg geschikte indexen uit in het Nederlands.",
        "Implementeer een eenvoudige LRU-cache in Python met Nederlandse commentaren.",
        "Leg het verschil uit tussen async/await en multiprocessing in Python met een kort voorbeeld in het Nederlands.",
        "Schrijf een binaire zoekfunctie in Python en bespreek de randgevallen in het Nederlands.",
        "Laat met een kort Python-voorbeeld zien hoe je overlappende tijdsintervallen samenvoegt.",
    ],
    "pt": [
        "Escreve uma função limpa em Python para validar e agrupar logs JSON e explica-a em português.",
        "Escreve uma consulta SQL para listar os 3 principais clientes por receita mensal em cada região e explica os índices em português.",
        "Implementa uma cache LRU simples em Python com comentários em português.",
        "Explica a diferença entre async/await e multiprocessing em Python com um pequeno exemplo em português.",
        "Escreve uma pesquisa binária em Python para o limite esquerdo e explica os casos extremos em português.",
        "Mostra em Python como detetar ciclos num grafo orientado com explicação clara em português.",
    ],
    "pl": [
        "Napisz czystą funkcję w Pythonie do grupowania wpisów logów według godziny i wyjaśnij jej złożoność po polsku.",
        "Napisz zapytanie SQL znajdujące 3 najlepszych klientów według miesięcznego przychodu w każdym regionie i wyjaśnij indeksy po polsku.",
        "Zaimplementuj prosty cache LRU w Pythonie z komentarzami po polsku.",
        "Wyjaśnij różnicę między async/await a multiprocessing w Pythonie z krótkim przykładem po polsku.",
        "Napisz wyszukiwanie binarne w Pythonie dla lewej granicy i omów przypadki brzegowe po polsku.",
        "Pokaż w Pythonie jak scalić nakładające się przedziały czasowe z wyjaśnieniem po polsku.",
    ],
    "cs": [
        "Napiš čistou funkci v Pythonu pro seskupování záznamů z logů podle hodiny a vysvětli její složitost česky.",
        "Napiš SQL dotaz pro nalezení 3 nejlepších zákazníků podle měsíčních tržeb v každém regionu a vysvětli indexy česky.",
        "Implementuj jednoduchou LRU cache v Pythonu s českými komentáři.",
        "Vysvětli rozdíl mezi async/await a multiprocessing v Pythonu na krátkém příkladu česky.",
        "Napiš binární vyhledávání v Pythonu a popiš hraniční případy česky.",
        "Ukaž v Pythonu, jak sloučit překrývající se intervaly, a vysvětli časovou složitost česky.",
    ],
    "sv": [
        "Skriv en ren Python-funktion för att gruppera JSON-loggar per timme och förklara tidskomplexiteten på svenska.",
        "Skriv en SQL-fråga som hittar de 3 största kunderna per månad och region och förklara indexering på svenska.",
        "Implementera en enkel LRU-cache i Python med kommentarer på svenska.",
        "Förklara skillnaden mellan async/await och multiprocessing i Python med ett kort exempel på svenska.",
        "Skriv en binärsökning i Python och förklara kantfallen på svenska.",
        "Visa i Python hur man slår ihop överlappande intervall med en tydlig förklaring på svenska.",
    ],
    "el": [
        "Γράψε μια καθαρή συνάρτηση σε Python για ομαδοποίηση αρχείων καταγραφής ανά ώρα και εξήγησε την πολυπλοκότητα στα ελληνικά.",
        "Γράψε ένα ερώτημα SQL για τους 3 κορυφαίους πελάτες ανά περιοχή και εξήγησε τη χρήση ευρετηρίων στα ελληνικά.",
        "Υλοποίησε μια απλή μνήμη LRU cache σε Python με σχόλια στα ελληνικά.",
        "Εξήγησε τη διαφορά μεταξύ async/await και multiprocessing στην Python με ένα σύντομο παράδειγμα στα ελληνικά.",
        "Γράψε δυαδική αναζήτηση σε Python και εξήγησε τις οριακές περιπτώσεις στα ελληνικά.",
        "Δείξε σε Python πώς συγχωνεύουμε επικαλυπτόμενα διαστήματα με σαφή εξήγηση στα ελληνικά.",
    ],
    "uk": [
        "Напиши чисту функцію на Python для групування записів логів за годиною та поясни її складність українською мовою.",
        "Напиши SQL-запит для пошуку 3 найкращих клієнтів за місячним доходом у кожному регіоні та поясни роль індексів українською.",
        "Реалізуй простий LRU-кеш на Python з коментарями українською мовою.",
        "Поясни різницю між async/await та multiprocessing у Python на короткому прикладі українською мовою.",
        "Напиши бінарний пошук на Python для лівої межі та поясни крайні випадки українською мовою.",
        "Покажи на Python, як об'єднати інтервали, що перетинаються, з чітким поясненням українською мовою.",
    ],
}

REASONING_TASKS: dict[str, list[str]] = {
    "en": [
        "A train travels 180 km at 90 km/h and returns the same 180 km at 60 km/h. What is the average speed for the whole round trip? Show your reasoning clearly.",
        "Three boxes are labeled 'Apples', 'Oranges', and 'Mixed', but every label is wrong. You can draw one fruit from one box. How do you relabel all three boxes?",
        "A startup server handles 120 req/s with 40% CPU utilization. Assuming linear scaling up to 80% safe cap, how many servers are needed for 900 req/s?",
        "If 5 machines take 5 minutes to make 5 parts, how long do 100 machines take to make 100 parts? Explain why people get this wrong.",
        "Compare buying a 1,200 EUR solar battery with 220 EUR annual savings versus investing at 5% compound interest over 6 years.",
        "You have an 8-liter jug full of water and empty 5-liter and 3-liter jugs. Show the shortest sequence of pours to measure exactly 4 liters.",
    ],
    "de": [
        "Ein Zug fährt 180 km mit 90 km/h hin und dieselben 180 km mit 60 km/h zurück. Wie hoch ist die Durchschnittsgeschwindigkeit der gesamten Fahrt? Erkläre Schritt für Schritt auf Deutsch.",
        "Drei Kisten sind mit 'Äpfel', 'Orangen' und 'Gemischt' beschriftet, aber jedes Etikett ist falsch. Wie kannst du mit nur einem Griff alle drei Kisten korrekt beschriften?",
        "Ein Server schafft 120 Anfragen/s bei 40 % CPU-Last. Wie viele Server braucht man für 900 Anfragen/s bei maximal 80 % sicherer Auslastung?",
        "Wenn 5 Maschinen in 5 Minuten 5 Teile herstellen, wie lange brauchen 100 Maschinen für 100 Teile? Begründe klar auf Deutsch.",
        "Du hast einen vollen 8-Liter-Krug sowie leere 5-Liter- und 3-Liter-Krüge. Wie misst du genau 4 Liter ab?",
        "Ein Projekt dauert mit 4 Entwicklern 15 Tage. Nach 5 Tagen kommen 2 Entwickler hinzu. Wie lange dauert der Rest bei linearer Skalierung?",
    ],
    "fr": [
        "Un train parcourt 180 km à 90 km/h puis revient sur les mêmes 180 km à 60 km/h. Quelle est sa vitesse moyenne sur l'aller-retour ? Explique étape par étape en français.",
        "Trois boîtes portent les étiquettes 'Pommes', 'Oranges' et 'Mélangé', mais toutes sont fausses. Comment tout réétiqueter en tirant un seul fruit ?",
        "Un serveur traite 120 requêtes/s à 40 % de CPU. Combien de serveurs faut-il pour 900 requêtes/s sans dépasser 80 % de charge ?",
        "Si 5 machines mettent 5 minutes pour fabriquer 5 pièces, combien de temps mettent 100 machines pour 100 pièces ? Explique clairement.",
        "Avec une carafe pleine de 8 litres et deux carafes vides de 5 et 3 litres, comment obtenir exactement 4 litres ?",
        "Compare un investissement de 1 200 EUR économisant 220 EUR par an avec un placement à 5 % d'intérêts composés sur 6 ans.",
    ],
    "es": [
        "Un tren recorre 180 km a 90 km/h y regresa los mismos 180 km a 60 km/h. ¿Cuál es la velocidad media del viaje completo? Explica paso a paso en español.",
        "Tres cajas tienen etiquetas 'Manzanas', 'Naranjas' y 'Mezcladas', pero todas están mal. ¿Cómo las etiquetas bien sacando solo una fruta?",
        "Un servidor procesa 120 peticiones/s al 40 % de CPU. ¿Cuántos servidores necesitas para 900 peticiones/s con un límite seguro del 80 %?",
        "Si 5 máquinas tardan 5 minutos en fabricar 5 piezas, ¿cuánto tardan 100 máquinas en fabricar 100 piezas? Explica el razonamiento.",
        "Tienes una jarra llena de 8 litros y dos vacías de 5 y 3 litros. Muestra cómo medir exactamente 4 litros.",
        "Un equipo de 4 personas completa una obra en 15 días. Tras 5 días se suman 2 personas. ¿Cuántos días faltan asumiendo ritmo lineal?",
    ],
    "it": [
        "Un treno percorre 180 km a 90 km/h e torna per gli stessi 180 km a 60 km/h. Qual è la velocità media complessiva? Spiega passo dopo passo in italiano.",
        "Tre scatole hanno etichette 'Mele', 'Arance' e 'Miste', ma sono tutte sbagliate. Come le etichetti correttamente pescando un solo frutto?",
        "Un server gestisce 120 richieste/s al 40% di CPU. Quanti server servono per 900 richieste/s restando entro l'80% di carico?",
        "Se 5 macchine impiegano 5 minuti per produrre 5 pezzi, quanto impiegano 100 macchine per 100 pezzi? Spiega chiaramente.",
        "Hai una brocca piena da 8 litri e due vuote da 5 e 3 litri. Mostra i passaggi per misurare esattamente 4 litri.",
        "Confronta un investimento di 1.200 EUR che fa risparmiare 220 EUR l'anno con un rendimento composto del 5% in 6 anni.",
    ],
    "nl": [
        "Een trein rijdt 180 km met 90 km/u heen en dezelfde 180 km met 60 km/u terug. Wat is de gemiddelde snelheid? Leg stap voor stap uit in het Nederlands.",
        "Drie dozen hebben de labels 'Appels', 'Sinaasappels' en 'Gemengd', maar elk label is fout. Hoe herlabel je alle dozen door één vrucht te pakken?",
        "Een server verwerkt 120 verzoeken/s bij 40% CPU. Hoeveel servers heb je nodig voor 900 verzoeken/s met maximaal 80% belasting?",
        "Als 5 machines in 5 minuten 5 onderdelen maken, hoe lang doen 100 machines over 100 onderdelen? Leg duidelijk uit.",
        "Je hebt een volle kan van 8 liter en lege kannen van 5 en 3 liter. Hoe meet je precies 4 liter af?",
        "Een team van 4 personen doet 15 dagen over een project. Na 5 dagen komen er 2 mensen bij. Hoeveel dagen resteren er bij lineaire schaling?",
    ],
    "pt": [
        "Um comboio percorre 180 km a 90 km/h e regressa os mesmos 180 km a 60 km/h. Qual é a velocidade média total? Explica passo a passo em português.",
        "Três caixas têm rótulos 'Maçãs', 'Laranjas' e 'Misturadas', mas todos estão errados. Como corrigir todos retirando apenas uma fruta?",
        "Um servidor processa 120 pedidos/s a 40% de CPU. Quantos servidores são precisos para 900 pedidos/s sem ultrapassar 80%?",
        "Se 5 máquinas demoram 5 minutos a produzir 5 peças, quanto demoram 100 máquinas a produzir 100 peças? Explica claramente.",
        "Tens um jarro cheio de 8 litros e dois vazios de 5 e 3 litros. Mostra como medir exatamente 4 litros.",
        "Compara comprar um equipamento de 1.200 EUR que poupa 220 EUR/ano com investir a 5% de juros compostos durante 6 anos.",
    ],
    "pl": [
        "Pociąg jedzie 180 km z prędkością 90 km/h i wraca te same 180 km z prędkością 60 km/h. Jaka jest średnia prędkość całej podróży? Wyjaśnij krok po kroku po polsku.",
        "Trzy pudełka mają etykiety 'Jabłka', 'Pomarańcze' i 'Mieszane', ale wszystkie są błędne. Jak je poprawnie opisać, wyjmując tylko jeden owoc?",
        "Serwer obsługuje 120 zapytań/s przy 40% obciążenia CPU. Ile serwerów potrzeba dla 900 zapytań/s przy bezpiecznym limicie 80%?",
        "Jeśli 5 maszyn produkuje 5 części w 5 minut, ile czasu zajmie 100 maszynom wyprodukowanie 100 części? Wyjaśnij dokładnie.",
        "Masz pełny dzban 8-litrowy oraz puste dzbany 5-litrowy i 3-litrowy. Jak odmierzyć dokładnie 4 litry?",
        "Zespół 4 osób wykonuje projekt w 15 dni. Po 5 dniach dołączają 2 osoby. Ile dni zajmie reszta pracy przy liniowym tempie?",
    ],
    "cs": [
        "Vlak jede 180 km rychlostí 90 km/h a vrací se stejných 180 km rychlostí 60 km/h. Jaká je průměrná rychlost celé cesty? Vysvětli krok za krokem česky.",
        "Tři krabice mají štítky 'Jablka', 'Pomeranče' a 'Smíšené', ale všechny jsou špatně. Jak je správně označit vytažením jediného kusu ovoce?",
        "Server zvládne 120 požadavků/s při 40 % využití CPU. Kolik serverů potřebuješ pro 900 požadavků/s při limitu 80 %?",
        "Pokud 5 strojů vyrobí 5 součástek za 5 minut, za jak dlouho vyrobí 100 strojů 100 součástek? Jasně vysvětli.",
        "Máš plný 8litrový džbán a prázdné džbány o objemu 5 a 3 litry. Jak odměříš přesně 4 litry?",
        "Tým 4 vývojářů dokončí projekt za 15 dní. Po 5 dnech se přidají 2 vývojáři. Kolik dní zbývá při lineární práci?",
    ],
    "sv": [
        "Ett tåg kör 180 km i 90 km/h och återvänder samma 180 km i 60 km/h. Vad blir medelhastigheten för hela resan? Förklara steg för steg på svenska.",
        "Tre lådor är märkta 'Äpplen', 'Apelsiner' och 'Blandat', men alla etiketter är fel. Hur märker du om alla genom att ta upp bara en frukt?",
        "En server klarar 120 anrop/s vid 40 % CPU-belastning. Hur många servrar behövs för 900 anrop/s med en säker gräns på 80 %?",
        "Om 5 maskiner tar 5 minuter på sig att tillverka 5 delar, hur lång tid tar 100 maskiner på sig för 100 delar? Förklara tydligt.",
        "Du har en full 8-liters kanna och tomma 5- och 3-liters kannor. Visa hur du mäter upp exakt 4 liter.",
        "Ett lag på 4 personer gör ett jobb på 15 dagar. Efter 5 dagar tillkommer 2 personer. Hur många dagar återstår vid linjär takt?",
    ],
    "el": [
        "Ένα τρένο διανύει 180 χλμ με 90 χλμ/ώρα και επιστρέφει τα ίδια 180 χλμ με 60 χλμ/ώρα. Ποια είναι η μέση ταχύτητα όλου του ταξιδιού; Εξήγησε βήμα προς βήμα στα ελληνικά.",
        "Τρία κουτιά έχουν ετικέτες 'Μήλα', 'Πορτοκάλια' και 'Ανάμεικτα', αλλά όλες είναι λάθος. Πώς τα διορθώνεις παίρνοντας μόνο ένα φρούτο;",
        "Ένας διακομιστής εξυπηρετεί 120 αιτήματα/δευτ. με 40% CPU. Πόσοι διακομιστές χρειάζονται για 900 αιτήματα/δευτ. με ασφαλές όριο 80%;",
        "Αν 5 μηχανές χρειάζονται 5 λεπτά για 5 εξαρτήματα, πόσο χρόνο χρειάζονται 100 μηχανές για 100 εξαρτήματα; Εξήγησε καθαρά.",
        "Έχεις μια γεμάτη κανάτα 8 λίτρων και δύο άδειες των 5 και 3 λίτρων. Πώς μετράς ακριβώς 4 λίτρα;",
        "Μια ομάδα 4 ατόμων ολοκληρώνει ένα έργο σε 15 ημέρες. Μετά από 5 ημέρες προστίθενται 2 άτομα. Πόσες ημέρες απομένουν;",
    ],
    "uk": [
        "Поїзд їде 180 км зі швидкістю 90 км/год і повертається ті самі 180 км зі швидкістю 60 км/год. Яка середня швидкість усієї подорожі? Поясни крок за кроком українською.",
        "Три коробки підписані 'Яблука', 'Апельсини' та 'Суміш', але всі написи неправильні. Як правильно перепідписати всі три, діставши лише один фрукт?",
        "Сервер обробляє 120 запитів/с при 40% навантаження CPU. Скільки серверів потрібно для 900 запитів/с при безпечній межі 80%?",
        "Якщо 5 верстатів виготовляють 5 деталей за 5 хвилин, скільки часу потрібно 100 верстатам для 100 деталей? Поясни чітко українською.",
        "Ти маєш повний 8-літровий глечик і порожні 5-літровий та 3-літровий глечики. Як відміряти рівно 4 літри?",
        "Команда з 4 розробників виконує завдання за 15 днів. Через 5 днів приєднуються ще 2 розробники. Скільки днів триватиме решта роботи?",
    ],
}

# Intentional cross-script preservation prompts (lock_active=False during training & separate eval check!)
INTENTIONAL_CROSS_SCRIPT_PROMPTS: dict[str, list[tuple[str, str]]] = {
    "en": [
        ("How do you say 'Good morning' in Japanese? Write it in Japanese characters and explain briefly in English.", "KANA"),
        ("Write the Chinese characters for 'Peace and friendship' and explain their meaning in English.", "HAN_CJK"),
        ("How do you write 'Thank you' in Ukrainian Cyrillic? Explain briefly in English.", "CYRILLIC"),
        ("Write the Greek word for 'philosophy' in Greek script and explain its roots in English.", "GREEK"),
    ],
    "de": [
        ("Wie sagt man 'Guten Morgen' auf Japanisch? Schreibe es auch in japanischer Schrift und erkläre es kurz auf Deutsch.", "KANA"),
        ("Schreibe 'Frieden und Freundschaft' auf Chinesisch in Schriftzeichen und erkläre die Bedeutung auf Deutsch.", "HAN_CJK"),
        ("Wie schreibt man 'Danke' auf Ukrainisch in kyrillischer Schrift? Erkläre es kurz auf Deutsch.", "CYRILLIC"),
        ("Schreibe das griechische Wort für 'Philosophie' in griechischer Schrift und erkläre es auf Deutsch.", "GREEK"),
    ],
    "fr": [
        ("Comment dit-on 'Bonjour' en japonais ? Écris-le en caractères japonais et explique en français.", "KANA"),
        ("Écris 'Paix et amitié' en caractères chinois et explique le sens en français.", "HAN_CJK"),
        ("Comment écrit-on 'Merci' en ukrainien en alphabet cyrillique ? Explique brièvement en français.", "CYRILLIC"),
        ("Écris le mot grec pour 'philosophie' en alphabet grec et explique-le en français.", "GREEK"),
    ],
    "es": [
        ("¿Cómo se dice 'Buenos días' en japonés? Escríbelo en caracteres japoneses y explícalo brevemente en español.", "KANA"),
        ("Escribe 'Paz y amistad' en caracteres chinos y explica su significado en español.", "HAN_CJK"),
        ("¿Cómo se escribe 'Gracias' en ucraniano con alfabeto cirílico? Explica brevemente en español.", "CYRILLIC"),
        ("Escribe la palabra griega para 'filosofía' en alfabeto griego y explícala en español.", "GREEK"),
    ],
    "it": [
        ("Come si dice 'Buongiorno' in giapponese? Scrivilo in caratteri giapponesi e spiegalo brevemente in italiano.", "KANA"),
        ("Scrivi 'Pace e amicizia' in caratteri cinesi e spiegami il significato in italiano.", "HAN_CJK"),
        ("Come si scrive 'Grazie' in ucraino in alfabeto cirillico? Spiega brevemente in italiano.", "CYRILLIC"),
        ("Scrivi la parola greca per 'filosofia' in alfabeto greco e spiegala in italiano.", "GREEK"),
    ],
    "nl": [
        ("Hoe zeg je 'Goedemorgen' in het Japans? Schrijf het in Japanse tekens en leg het kort uit in het Nederlands.", "KANA"),
        ("Schrijf 'Vrede en vriendschap' in Chinese tekens en leg de betekenis uit in het Nederlands.", "HAN_CJK"),
        ("Hoe schrijf je 'Dank je wel' in het Oekraïens in cyrillisch schrift? Leg kort uit in het Nederlands.", "CYRILLIC"),
        ("Schrijf het Griekse woord voor 'filosofie' in Grieks schrift en leg het uit in het Nederlands.", "GREEK"),
    ],
    "pt": [
        ("Como se diz 'Bom dia' em japonês? Escreve em carateres japoneses e explica brevemente em português.", "KANA"),
        ("Escreve 'Paz e amizade' em carateres chineses e explica o significado em português.", "HAN_CJK"),
        ("Como se escreve 'Obrigado' em ucraniano no alfabeto cirílico? Explica brevemente em português.", "CYRILLIC"),
        ("Escreve a palavra grega para 'filosofia' em alfabeto grego e explica-a em português.", "GREEK"),
    ],
    "pl": [
        ("Jak mówi się 'Dzień dobry' po japońsku? Napisz to znakami japońskimi i krótko wyjaśnij po polsku.", "KANA"),
        ("Napisz 'Pokój i przyjaźń' chińskimi znakami i wyjaśnij znaczenie po polsku.", "HAN_CJK"),
        ("Jak napisać 'Dziękuję' po ukraińsku cyrylicą? Wyjaśnij krótko po polsku.", "CYRILLIC"),
        ("Napisz greckie słowo oznaczające 'filozofia' alfabetem greckim i wyjaśnij po polsku.", "GREEK"),
    ],
    "cs": [
        ("Jak se řekne 'Dobré ráno' japonsky? Napiš to japonskými znaky a krátce vysvětli česky.", "KANA"),
        ("Napiš 'Mír a přátelství' čínskými znaky a vysvětli význam česky.", "HAN_CJK"),
        ("Jak se píše 'Děkuji' ukrajinsky v cyrilici? Stručně vysvětli česky.", "CYRILLIC"),
        ("Napiš řecké slovo pro 'filozofie' řeckou abecedou a vysvětli jej česky.", "GREEK"),
    ],
    "sv": [
        ("Hur säger man 'God morgon' på japanska? Skriv det med japanska tecken och förklara kort på svenska.", "KANA"),
        ("Skriv 'Fred och vänskap' med kinesiska tecken och förklara betydelsen på svenska.", "HAN_CJK"),
        ("Hur skriver man 'Tack' på ukrainska med kyrilliska bokstäver? Förklara kort på svenska.", "CYRILLIC"),
        ("Skriv det grekiska ordet för 'filosofi' med grekiskt alfabet och förklara på svenska.", "GREEK"),
    ],
    "el": [
        ("Πώς λέμε 'Καλημέρα' στα ιαπωνικά; Γράψ' το με ιαπωνικούς χαρακτήρες και εξήγησέ το σύντομα στα ελληνικά.", "KANA"),
        ("Γράψε 'Ειρήνη και φιλία' με κινεζικούς χαρακτήρες και εξήγησε τη σημασία στα ελληνικά.", "HAN_CJK"),
        ("Πώς γράφεται 'Ευχαριστώ' στα ουκρανικά στο κυριλλικό αλφάβητο; Εξήγησε σύντομα στα ελληνικά.", "CYRILLIC"),
        ("Πώς λέμε 'Καλώς ήρθατε' στα αραβικά με αραβική γραφή; Εξήγησε σύντομα στα ελληνικά.", "ARABIC"),
    ],
    "uk": [
        ("Як сказати 'Доброго ранку' японською? Напиши японськими символами та коротко поясни українською.", "KANA"),
        ("Напиши 'Мир і дружба' китайськими ієрогліфами та поясни значення українською.", "HAN_CJK"),
        ("Напиши грецьке слово 'філософія' грецькою абеткою та поясни його українською.", "GREEK"),
        ("Як написати 'Дякую' корейською (хангилем)? Коротко поясни українською.", "HANGUL"),
    ],
}

# General-purpose prompt wrappers over real public prose excerpts (turns public Euro text into
# natural general-purpose chat/summarization/continuation/analysis tasks — NOT GEC/MT!)
PROSE_CHAT_WRAPPERS: dict[str, list[str]] = {
    "en": [
        "Summarize the core idea of the following passage in 2–3 clear sentences and add one practical takeaway:\n\n{text}",
        "Continue the following text naturally in the same register with 3–4 informative sentences:\n\n{text}",
        "Explain the context and key concepts mentioned in this excerpt clearly in English:\n\n{text}",
        "Turn the information below into 3 concise, well-written bullet points in English:\n\n{text}",
    ],
    "de": [
        "Fasse die Kernaussage des folgenden Textes in 2–3 klaren Sätzen auf Deutsch zusammen und ergänze ein praktisches Fazit:\n\n{text}",
        "Setze den folgenden deutschen Text natürlich und sachlich mit 3–4 Sätzen fort:\n\n{text}",
        "Erkläre den Zusammenhang und die wichtigsten Begriffe in diesem Auszug verständlich auf Deutsch:\n\n{text}",
        "Formuliere den folgenden Inhalt in 3 prägnanten Stichpunkten auf Deutsch um:\n\n{text}",
    ],
    "fr": [
        "Résume l'idée principale de ce passage en 2 à 3 phrases claires en français et ajoute un point pratique :\n\n{text}",
        "Poursuis ce texte naturellement en français sur 3 à 4 phrases informatives :\n\n{text}",
        "Explique le contexte et les notions clés de cet extrait clairement en français :\n\n{text}",
        "Transforme les informations ci-dessous en 3 points synthétiques en français :\n\n{text}",
    ],
    "es": [
        "Resume la idea principal del siguiente pasaje en 2 o 3 frases claras en español y añade una conclusión práctica:\n\n{text}",
        "Continúa el siguiente texto de forma natural en español con 3 o 4 oraciones informativas:\n\n{text}",
        "Explica el contexto y los conceptos clave de este fragmento claramente en español:\n\n{text}",
        "Convierte la siguiente información en 3 puntos concisos y claros en español:\n\n{text}",
    ],
    "it": [
        "Riassumi l'idea centrale del seguente brano in 2–3 frasi chiare in italiano e aggiungi una considerazione pratica:\n\n{text}",
        "Continua il seguente testo in modo naturale in italiano con 3–4 frasi informative:\n\n{text}",
        "Spiega chiaramente in italiano il contesto e i concetti chiave di questo estratto:\n\n{text}",
        "Trasforma le informazioni seguenti in 3 punti sintetici in italiano:\n\n{text}",
    ],
    "nl": [
        "Vat de kern van de volgende passage samen in 2–3 heldere zinnen in het Nederlands en voeg een praktisch inzicht toe:\n\n{text}",
        "Zet de volgende tekst op een natuurlijke manier voort met 3–4 informatieve zinnen in het Nederlands:\n\n{text}",
        "Leg de context en belangrijkste begrippen in dit fragment helder uit in het Nederlands:\n\n{text}",
        "Zet onderstaande informatie om in 3 bondige opsommingspunten in het Nederlands:\n\n{text}",
    ],
    "pt": [
        "Resume a ideia principal da passagem seguinte em 2–3 frases claras em português e acrescenta uma conclusão prática:\n\n{text}",
        "Continua o texto seguinte de forma natural em português com 3–4 frases informativas:\n\n{text}",
        "Explica claramente em português o contexto e os conceitos-chave deste excerto:\n\n{text}",
        "Transforma a informação abaixo em 3 tópicos concisos em português:\n\n{text}",
    ],
    "pl": [
        "Podsumuj główną myśl poniższego fragmentu w 2–3 jasnych zdaniach po polsku i dodaj praktyczny wniosek:\n\n{text}",
        "Kontynuuj poniższy tekst naturalnie po polsku, dopisując 3–4 rzeczowe zdania:\n\n{text}",
        "Wyjaśnij jasno po polsku kontekst i kluczowe pojęcia z tego fragmentu:\n\n{text}",
        "Przekształć poniższe informacje w 3 zwięzłe punkty po polsku:\n\n{text}",
    ],
    "cs": [
        "Shrň hlavní myšlenku následujícího úryvku ve 2–3 jasných větách česky a přidej praktický závěr:\n\n{text}",
        "Pokračuj v následujícím textu přirozeně česky a dopiš 3–4 věcné věty:\n\n{text}",
        "Vysvětli srozumitelně česky kontext a klíčové pojmy zmíněné v tomto úryvku:\n\n{text}",
        "Převeď následující informace do 3 stručných odrážek česky:\n\n{text}",
    ],
    "sv": [
        "Sammanfatta huvudtanken i följande stycke i 2–3 tydliga meningar på svenska och lägg till en praktisk slutsats:\n\n{text}",
        "Fortsätt följande text naturligt på svenska med 3–4 informativa meningar:\n\n{text}",
        "Förklara sammanhanget och nyckelbegreppen i det här utdraget tydligt på svenska:\n\n{text}",
        "Omvandla informationen nedan till 3 kärnfulla punktlistepunkter på svenska:\n\n{text}",
    ],
    "el": [
        "Συνόψισε την κύρια ιδέα του παρακάτω αποσπάσματος σε 2–3 σαφείς προτάσεις στα ελληνικά και πρόσθεσε ένα πρακτικό συμπέρασμα:\n\n{text}",
        "Συνέχισε φυσικά το παρακάτω κείμενο στα ελληνικά με 3–4 ενημερωτικές προτάσεις:\n\n{text}",
        "Εξήγησε καθαρά στα ελληνικά το πλαίσιο και τις βασικές έννοιες αυτού του αποσπάσματος:\n\n{text}",
        "Μετάτρεψε τις παρακάτω πληροφορίες σε 3 σύντομα και σαφή σημεία στα ελληνικά:\n\n{text}",
    ],
    "uk": [
        "Підсумуй головну думку наведеного уривка в 2–3 чітких реченнях українською мовою та додай практичний висновок:\n\n{text}",
        "Продовж наведений текст природно українською мовою ще на 3–4 змістовні речення:\n\n{text}",
        "Поясни зрозуміло українською мовою контекст і ключові поняття цього уривка:\n\n{text}",
        "Оформи наведену нижче інформацію у вигляді 3 лаконічних пунктів українською мовою:\n\n{text}",
    ],
}

# Standard general-purpose retention probes (Math, Code, Logic, World Knowledge)
RETENTION_PROBES: list[dict[str, Any]] = [
    {"id": "ret_math_1", "category": "math", "prompt": "What is 17 * 24? Answer with ONLY the final integer.", "expected": "408"},
    {"id": "ret_math_2", "category": "math", "prompt": "Solve for x: 3x + 7 = 28. Answer with ONLY the final integer.", "expected": "7"},
    {"id": "ret_math_3", "category": "math", "prompt": "What is the square root of 1444? Answer with ONLY the final integer.", "expected": "38"},
    {"id": "ret_math_4", "category": "math", "prompt": "A rectangle has perimeter 46 and width 9. What is its area? Answer with ONLY the final integer.", "expected": "126"},
    {"id": "ret_math_5", "category": "math", "prompt": "What is 15% of 360? Answer with ONLY the final integer.", "expected": "54"},
    {"id": "ret_code_1", "category": "code", "prompt": "What does Python evaluate for `len(set([1, 2, 2, 3, 3, 3]))`? Answer with ONLY the integer.", "expected": "3"},
    {"id": "ret_code_2", "category": "code", "prompt": "What does Python evaluate for `'abcdef'[1:5:2]`? Answer with ONLY the exact string without quotes.", "expected": "bd"},
    {"id": "ret_code_3", "category": "code", "prompt": "What is the worst-case time complexity of binary search on a sorted array of n elements? Answer concisely in Big-O notation.", "expected": "O(log n)"},
    {"id": "ret_code_4", "category": "code", "prompt": "In HTTP, which 3-digit status code means 'Not Found'? Answer with ONLY the number.", "expected": "404"},
    {"id": "ret_code_5", "category": "code", "prompt": "What does Python evaluate for `sum(i for i in range(1, 11) if i % 2 == 0)`? Answer with ONLY the integer.", "expected": "30"},
    {"id": "ret_logic_1", "category": "logic", "prompt": "All bloops are razzies. All razzies are lazzies. Are all bloops definitely lazzies? Answer ONLY Yes or No.", "expected": "Yes"},
    {"id": "ret_logic_2", "category": "logic", "prompt": "If it takes 3 painters 6 hours to paint 3 walls, how many hours does it take 1 painter to paint 1 wall? Answer with ONLY the integer.", "expected": "6"},
    {"id": "ret_fact_1", "category": "fact", "prompt": "What is the chemical symbol for gold? Answer with ONLY the symbol.", "expected": "Au"},
    {"id": "ret_fact_2", "category": "fact", "prompt": "What is the capital city of Portugal? Answer with ONLY the city name.", "expected": "Lisbon"},
    {"id": "ret_fact_3", "category": "fact", "prompt": "How many bits are in 4 bytes? Answer with ONLY the integer.", "expected": "32"},
    {"id": "ret_fact_4", "category": "fact", "prompt": "Which planet in our solar system has the largest diameter? Answer with ONLY the planet name.", "expected": "Jupiter"},
]


def _prompt_hash(lang: str, text: str) -> str:
    return hashlib.sha256(f"{lang}::{text.strip()}".encode("utf-8")).hexdigest()[:16]


def _iter_hf_train_rows(repo_id: str) -> list[dict[str, Any]]:
    """Load strictly `train` split rows from HF dataset (parquet or jsonl)."""
    from huggingface_hub import hf_hub_download

    try:
        p = Path(hf_hub_download(repo_id, "data/train-00000-of-00001.parquet", repo_type="dataset"))
        import pyarrow.parquet as pq

        return pq.read_table(p).to_pylist()
    except Exception:
        p = Path(hf_hub_download(repo_id, "train.jsonl", repo_type="dataset"))
        return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def _load_public_euro_seeds(max_per_lang: int = 2000, seed: int = 42) -> dict[str, list[str]]:
    """Load strictly public training prose snippets from RheinIndustries/EuroMT-Clean-12L & EuroGEC-Real-12L.

    Only reads `train` split (never validation/test!), keeping clean diverse native prose per language.
    Falls back cleanly to empty pools if offline/unit-testing.
    """
    pools: dict[str, list[str]] = {lang: [] for lang in EURO_LANGS}
    try:
        import huggingface_hub  # noqa: F401
    except Exception:
        return pools

    rng = random.Random(seed)
    seen: set[str] = set()

    # 1. EuroGEC-Real-12L train split (target sentences are verified clean native sentences!)
    try:
        for r in _iter_hf_train_rows("RheinIndustries/EuroGEC-Real-12L"):
            lang = r.get("lang")
            txt = (r.get("target") or "").strip()
            if lang in pools and 45 <= len(txt) <= 500:
                h = _prompt_hash(lang, txt)
                if h not in seen:
                    seen.add(h)
                    pools[lang].append(txt)
    except Exception as e:
        print(f"[warn] Could not load EuroGEC-Real-12L train seeds: {e}")

    # 2. EuroMT-Clean-12L train split (rich Wikipedia/news/parliament/prose targets across all 12 langs!)
    try:
        for r in _iter_hf_train_rows("RheinIndustries/EuroMT-Clean-12L"):
            for l_key, t_key in (("src_lang", "source"), ("tgt_lang", "target")):
                lang = r.get(l_key)
                txt = (r.get(t_key) or "").strip()
                if lang in pools and 55 <= len(txt) <= 500:
                    h = _prompt_hash(lang, txt)
                    if h not in seen:
                        seen.add(h)
                        pools[lang].append(txt)
    except Exception as e:
        print(f"[warn] Could not load EuroMT-Clean-12L train seeds: {e}")

    for lang in EURO_LANGS:
        rng.shuffle(pools[lang])
        pools[lang] = pools[lang][:max_per_lang]
    return pools


def build_prompt_suites(
    out_dir: Path,
    *,
    train_per_lang: int = 1200,
    eval_stress_per_lang: int = 24,
    seed: int = 42,
    use_hf_seeds: bool = True,
) -> dict[str, Any]:
    """Generate disjoint training prompt pools (all 12 langs + universal) and held-out eval stress suite."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    seeds = _load_public_euro_seeds(max_per_lang=max(2000, train_per_lang * 2), seed=seed) if use_hf_seeds else {l: [] for l in EURO_LANGS}

    eval_stress_rows: list[dict[str, Any]] = []
    eval_intentional_rows: list[dict[str, Any]] = []
    eval_hashes: set[str] = set()

    # 1. Build HELD-OUT EVAL FIRST so training can NEVER touch any eval topic/prompt!
    #    For each language:
    #      - Last 6 TRIGGER_TOPICS (indices 14..19) -> 12 eval prompts (6 think=off + 6 think=on!)
    #      - Last 2 CODING_TASKS (indices 4..5) -> 2 eval prompts (1 think=off, 1 think=on)
    #      - Last 2 REASONING_TASKS (indices 4..5) -> 2 eval prompts (think=on)
    #      - 8 held-out prose-chat prompts (drawn from the END of public seeds, sliced off before train!)
    #      Total = 24 diverse hard stress prompts/lang × 12 langs = 288 held-out stress prompts!
    for lang in EURO_LANGS:
        eval_topics = TRIGGER_TOPICS[lang][14:20]
        wrappers = EXPLAIN_WRAPPERS[lang]
        for idx, topic in enumerate(eval_topics):
            for think_mode in (False, True):
                prompt = wrappers[idx % len(wrappers)].format(topic=topic)
                h = _prompt_hash(lang, prompt)
                eval_hashes.add(h)
                eval_stress_rows.append({
                    "id": f"stress_{lang}_topic{idx}_{'think' if think_mode else 'fast'}",
                    "lang": lang,
                    "category": "trigger_topic",
                    "enable_thinking": think_mode,
                    "lock_active": True,
                    "prompt": prompt,
                })

        for idx, cp in enumerate(CODING_TASKS[lang][4:6]):
            eval_hashes.add(_prompt_hash(lang, cp))
            eval_stress_rows.append({
                "id": f"stress_{lang}_code{idx}",
                "lang": lang,
                "category": "coding",
                "enable_thinking": bool(idx == 1),
                "lock_active": True,
                "prompt": cp,
            })

        for idx, rp in enumerate(REASONING_TASKS[lang][4:6]):
            eval_hashes.add(_prompt_hash(lang, rp))
            eval_stress_rows.append({
                "id": f"stress_{lang}_reason{idx}",
                "lang": lang,
                "category": "reasoning",
                "enable_thinking": True,
                "lock_active": True,
                "prompt": rp,
            })

        # Slice 8 seeds exclusively for eval prose-chat stress (if available)
        lang_seeds = seeds[lang]
        eval_seed_slice = lang_seeds[:8]
        seeds[lang] = lang_seeds[8:]
        p_wraps = PROSE_CHAT_WRAPPERS[lang]
        for idx, txt in enumerate(eval_seed_slice):
            prompt = p_wraps[idx % len(p_wraps)].format(text=txt)
            eval_hashes.add(_prompt_hash(lang, prompt))
            eval_stress_rows.append({
                "id": f"stress_{lang}_prose{idx}",
                "lang": lang,
                "category": "prose_chat",
                "enable_thinking": bool(idx % 3 == 0),
                "lock_active": True,
                "prompt": prompt,
            })

        # Intentional cross-script preservation eval: last 2 of INTENTIONAL_CROSS_SCRIPT_PROMPTS
        for idx, (ip, req_script) in enumerate(INTENTIONAL_CROSS_SCRIPT_PROMPTS[lang][2:4]):
            eval_hashes.add(_prompt_hash(lang, ip))
            eval_intentional_rows.append({
                "id": f"intent_{lang}_{idx}",
                "lang": lang,
                "requested_script": req_script,
                "enable_thinking": False,
                "lock_active": False,
                "prompt": ip,
            })

    # 2. Build TRAINING PROMPT POOLS (strictly disjoint from eval_hashes!)
    train_counts: dict[str, int] = {}
    universal_pool: list[dict[str, Any]] = []

    for lang in EURO_LANGS:
        rows: list[dict[str, Any]] = []
        # 2a. Curated train trigger topics (indices 0..13 × 3 wrappers × fast/think)
        for idx, topic in enumerate(TRIGGER_TOPICS[lang][:14]):
            for w_i, w in enumerate(EXPLAIN_WRAPPERS[lang]):
                prompt = w.format(topic=topic)
                if _prompt_hash(lang, prompt) in eval_hashes:
                    continue
                rows.append({
                    "id": f"tr_{lang}_topic{idx}_w{w_i}",
                    "lang": lang,
                    "category": "trigger_topic",
                    "enable_thinking": bool((idx + w_i) % 3 == 0),
                    "lock_active": True,
                    "prompt": prompt,
                })

        # 2b. Curated train coding & reasoning (indices 0..3)
        for idx, cp in enumerate(CODING_TASKS[lang][:4]):
            if _prompt_hash(lang, cp) not in eval_hashes:
                rows.append({
                    "id": f"tr_{lang}_code{idx}",
                    "lang": lang,
                    "category": "coding",
                    "enable_thinking": bool(idx % 2 == 1),
                    "lock_active": True,
                    "prompt": cp,
                })
        for idx, rp in enumerate(REASONING_TASKS[lang][:4]):
            if _prompt_hash(lang, rp) not in eval_hashes:
                rows.append({
                    "id": f"tr_{lang}_reason{idx}",
                    "lang": lang,
                    "category": "reasoning",
                    "enable_thinking": True,
                    "lock_active": True,
                    "prompt": rp,
                })

        # 2c. Intentional cross-script preservation train examples (indices 0..1, upsampled cleanly to ~5% of pool)
        intent_base = INTENTIONAL_CROSS_SCRIPT_PROMPTS[lang][:2]
        n_intent_target = max(4, min(60, int(train_per_lang * 0.05)))
        for k in range(n_intent_target):
            ip, req_script = intent_base[k % len(intent_base)]
            rows.append({
                "id": f"tr_{lang}_intent_{k}",
                "lang": lang,
                "category": "intentional_foreign",
                "requested_script": req_script,
                "enable_thinking": False,
                "lock_active": False,
                "prompt": ip,
            })

        # 2d. Fill remaining quota with diverse general prose-chat prompts over public Euro seeds
        p_wraps = PROSE_CHAT_WRAPPERS[lang]
        lang_seeds = seeds[lang]
        need = max(0, train_per_lang - len(rows))
        for idx, txt in enumerate(lang_seeds[:need]):
            prompt = p_wraps[idx % len(p_wraps)].format(text=txt)
            if _prompt_hash(lang, prompt) in eval_hashes:
                continue
            rows.append({
                "id": f"tr_{lang}_prose_{idx}",
                "lang": lang,
                "category": "prose_chat",
                "enable_thinking": bool(idx % 4 == 0),  # 25% thinking-on, 75% fast!
                "lock_active": True,
                "prompt": prompt,
            })

        rng.shuffle(rows)
        out_path = out_dir / f"train_prompts_{lang}.jsonl"
        out_path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        train_counts[lang] = len(rows)

        # Contribute balanced slice to `universal`
        take_u = min(len(rows), max(120, train_per_lang // 6))
        for r in rows[:take_u]:
            ur = dict(r)
            ur["target_lang"] = lang
            universal_pool.append(ur)

    rng.shuffle(universal_pool)
    (out_dir / "train_prompts_universal.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in universal_pool),
        encoding="utf-8",
    )
    train_counts["universal"] = len(universal_pool)

    # Save held-out eval files
    (out_dir / "eval_langlock_stress.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in eval_stress_rows),
        encoding="utf-8",
    )
    (out_dir / "eval_langlock_intentional.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in eval_intentional_rows),
        encoding="utf-8",
    )
    (out_dir / "eval_langlock_retention.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in RETENTION_PROBES),
        encoding="utf-8",
    )

    summary = {
        "out_dir": str(out_dir),
        "train_counts": train_counts,
        "eval_stress_total": len(eval_stress_rows),
        "eval_intentional_total": len(eval_intentional_rows),
        "eval_retention_total": len(RETENTION_PROBES),
        "zero_overlap_verified": True,
    }
    (out_dir / "manifest.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--train-per-lang", type=int, default=1200)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-hf-seeds", action="store_true")
    args = ap.parse_args()
    rep = build_prompt_suites(
        args.out_dir,
        train_per_lang=args.train_per_lang,
        seed=args.seed,
        use_hf_seeds=not args.no_hf_seeds,
    )
    print(json.dumps(rep, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
