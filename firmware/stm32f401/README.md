# Firmware de la carte de sécurité — STM32F401RE

Application C pour NUCLEO-F401RE, compilée en ARM Cortex-M4 avec FPU.

## Où commencer

La Nucleo s’enfiche sur la carte de sécurité par J14 (CN7) et J15 (CN10) ; J5 donne accès aux mêmes signaux pour une carte microcontrôleur séparée (ne jamais brancher les deux pilotes en même temps). Le brochage est dans `pinmap.csv` et dans la documentation de la carte (chapitre « MCU interface and monitoring »).

La compilation produit les images `circuit_safety.elf` et `.bin` dans `build/production/`, la version de banc dans `build/bench/` et la variante USART1 (TX/RX de J5 au lieu du port virtuel ST-LINK) dans `build/production_uart1/`.

**La version de production refuse la configuration avec le profil d’exemple.** Les coefficients réels du coupleur, des détecteurs, du transducteur et des délais de coupure doivent venir de mesures. Le profil fourni est explicitement synthétique ; il ne permet aucune conclusion médicale. La version de banc accepte ce profil uniquement pour caractériser le système sur une charge et des signaux de test.

**Fantômes au-dessus des limites FDA.** `profiles/phantom_bench_above_fda.json` (aucun plafond acoustique : MI, ISPPA et ISPTA ne limitent plus ; restent le plafond de 100 W électriques de la carte et les puissances de la configuration) et la configuration `profiles/phantom_shot_example.json` servent aux essais sur fantôme ou en cuve. Le profil est marqué banc : l'image de production le refuse, seule `python firmware/stm32f401/build.py --bench --profile firmware/stm32f401/profiles/phantom_bench_above_fda.json` l'accepte. Jamais sur une personne ni un animal. Les coefficients acoustiques sont des valeurs de remplacement : les dériver pour le transducteur réel (`tools/profile_from_transducer.py`), puis régler la configuration (puissances crête et moyennes) selon les limites propres du transducteur (tension, rapport cyclique, échauffement). La GUI en mode Phantom n'applique que le plafond matériel (100 W crête sur 50 Ω, soit 100 V) ; hors de ce mode elle garde les limites FDA de `safety/fda_limits.json`.

## Fonctionnement

Le MCU ne pilote le bus SPI2, les chip selects, LDAC et l’impulsion du watchdog externe que si le +3,3 V de la carte est présent (mesure sur PB1, toutes les 100 ms hors tir) ; sinon ces broches restent en haute impédance, pour qu’une Nucleo alimentée seule par USB n’alimente pas la carte par ses entrées.

Au démarrage, Out et CONFIG_VALID restent bas. Les demandes de gamme restent à zéro. La carte échantillonne PA0 et PA1 en continu, avec ADC1 déclenché par TIM2 et transfert DMA. La cible est 200 000 paires par seconde, donc dix paires pendant une impulsion de 50 µs. Les deux conversions sont successives, pas simultanées.

La fenêtre courte est configurable de 1 à 1 000 ms ; la fenêtre longue couvre 10 000 ms. L’historique est conservé entre tirs, après STOP et après effacement d’un défaut. Au démarrage, l’exposition antérieure est inconnue : le calcul impose dix secondes de mesure sans activité avant d’autoriser une configuration. Une perte de données impose à nouveau cette période de reconstitution ; un arrêt normal n’impose pas dix secondes de pause, mais un établissement calme de 20 ms et le respect du budget restant.

La GUI transmet un profil identifié, la fréquence, les plafonds électriques et acoustiques et la durée de permission. Le firmware abaisse le plafond incident selon le minimum des limites demandées, MI et ISppa, en utilisant les coefficients conservateurs du profil. Il limite la moyenne longue selon la limite ISpta convertie. Il choisit séparément la gamme de J1 et celle de J2, programme le DAC et vérifie ses registres.

Le DAC utilise sa référence interne 2,5 V : la netlist montre que VREF_2V5 n’est relié qu’à U17, C46 et TP5. La référence U38/HW_REF2V5 est distincte. Le pilote conserve donc la référence interne active ; GAIN=0x010F règle la division de référence par 2 et le gain par 2 sur les quatre voies (pleine échelle = VREF = 2,5 V, comme les broches REFDIV et GAIN câblées à 3,3 V) : la fiche déconseille ÷1 avec ×1 (VREF/DIV doit rester sous VDD/2 quand VDD < 5 V, sinon alarme de référence et sorties à 0 V). SYNC=0xFF0F conserve les bits réservés de la fiche et permet le chargement des quatre sorties par LDAC. La lecture SPI ne suffit pas : les tensions des quatre seuils sont ensuite relues via le MCP3208.

Après au moins 30 ms et deux scans cohérents après établissement, CONFIG_VALID monte et mémorise les gammes dans U78. Les retours ACT sont contrôlés. L’opérateur doit alors armer physiquement avec SW2. START ne peut monter Out qu’après cet armement et avec le bon identifiant de configuration. Une nouvelle configuration retire toujours les permissions avant toute écriture.

La durée maximale autorisée par le protocole logiciel est de 30 minutes, avec un minimum de 50 µs ; ce sont des bornes techniques du compteur, pas des prescriptions d’exposition. TIM5 programme une échéance d’arrêt ; son interruption retire Out et CONFIG_VALID, même si la boucle principale est occupée. La latence réelle d’interruption et d’extinction doit être mesurée. Le firmware ne génère ni porteuse ni train d’impulsions : l’AWG existant conserve cette fonction, et la permission de la carte encadre le tir.

## Moyennes et marge de sécurité

La mesure RMS est convertie en borne supérieure de puissance à partir du gain, du zéro, de l’erreur et du plancher du profil. Le carré est calculé avant l’intégration. L’acquisition reste continue, y compris après la fin du GATE : la décroissance du détecteur n’est pas jetée.

Pour éviter qu’un détecteur lent ou une mesure restée basse ne masque l’énergie d’une impulsion courte, le calcul garde aussi une borne fondée sur le plafond instantané programmé et le temps GATE_OUT effectivement capturé par TIM4. Chaque intervalle de 1 ms retient la plus grande de la mesure intégrée et de cette estimation conservatrice. Cette dernière est majorée pour l’incertitude temporelle, sans dépasser une milliseconde complète au plafond instantané. Choisir le plafond instantané du tir selon sa puissance prévue et la marge validée, plutôt que laisser un plafond global élevé pour une émission très faible. Il s’agit d’un budget supérieur de sécurité ; il peut couper avant une moyenne issue de la seule mesure RMS.

Une réserve d’énergie couvre le temps nécessaire à la coupure si tout le logiciel cesse de progresser, jusqu’au watchdog externe et à l’extinction de l’amplificateur. Si la réserve dépasse à elle seule le budget d’une fenêtre, la configuration est refusée même pour un tir court : le délai de secours et le protocole réel devront être qualifiés ensemble. La valeur d’exemple de 20 ms n’est pas une mesure. Elle doit être remplacée et qualifiée sur le vrai système. L’exposition passée reste prise en compte même si l’on baisse le plafond du tir suivant.

Les coefficients acoustiques doivent être des bornes supérieures valides sur l’ensemble des conditions retenues. Le firmware ne mesure pas la pression acoustique, le champ spatial, la transmission crânienne, la température, ni la fréquence réelle de la porteuse. Le profil et l’AWG doivent correspondre au transducteur, à la fréquence et au régime qualifiés. Une moyenne électrique sur 10 s ne devient pas automatiquement une ISpta réglementaire ou une garantie thermique.

## Défauts et watchdogs

Un dépassement RMS ou de moyenne, une erreur de seuil/gamme, une acquisition périmée, une perte de liaison, un dépassement de capture, un arrêt matériel ou une incohérence de sortie retire Out et CONFIG_VALID. Un état FAULT ne se réarme pas tout seul. CLEAR ne vide pas l’historique ; reconfigurer puis réappuyer sur SW2 reste nécessaire.

Le watchdog externe reçoit des fronts descendants espacés de 4 ms, produits par la boucle principale après les contrôles. Aucun timer ou ISR ne le maintient en vie indépendamment de cette boucle. L’IWDG interne est activé ; un défaut traité correctement peut rester affiché en entretenant uniquement l’IWDG, tandis que le watchdog externe reste arrêté. Un blocage complet finit par réinitialiser le MCU, avec permissions basses et nouvelle attente de démarrage.

La GUI doit envoyer un heartbeat valide au moins toutes les 50 ms. La limite demandée doit rester entre 50 et 250 ms. Les trames portent une session, un numéro croissant et un CRC32. Une ancienne trame ne renouvelle pas le délai. Un STOP avec CRC valide est toujours accepté, même provenant d’une ancienne session. ESTOP (arrêt d’urgence) est accepté de la même façon mais verrouille le défaut STOP : la carte reste en FAULT jusqu’à un CLEAR. Le protocole n’est pas une authentification contre un hôte hostile.

## Horloge de la Nucleo

Le cœur fonctionne à 80 MHz à partir du MCO 8 MHz du ST-LINK en HSE bypass. Le firmware exige cette source : il ne remplace pas silencieusement l’horloge par le RC interne. Le contrôle CSS retire les permissions via NMI si la source disparaît. Sur MB1136 C-02 ou plus récente, cette configuration est normalement prévue ; sur une ancienne carte, vérifier les ponts selon UM1724, section 7.9.1 : SB55 ouvert, SB54 fermé, SB16/SB50 fermés, R35/R37 retirées. Ne modifier la carte qu’après vérification de sa révision. Garder le ST-LINK alimenté, y compris pour la variante USART1. Aucune liaison USB du MCU cible ni quartz externe supplémentaire n’est utilisé.

## Interface PC

Par défaut : USART2 sur PA2/PA3, 115 200 bauds, 8N1, via le port virtuel USB du ST-LINK de la Nucleo, avec ses ponts série par défaut. L’autre image utilise USART1 sur PA9/PA10 et J5/9–10. Ce sont des niveaux logiques 3,3 V ; un connecteur DB9 ne garantit pas une interface RS-232 compatible.

L’adaptateur Python est `tools/safety_client.py`. Son thread de réception ne produit aucun heartbeat. La vraie boucle de supervision de la GUI doit appeler `renew()` régulièrement ; un thread indépendant qui continuerait pendant un blocage de la GUI annulerait cette protection. La console `software/GUI_tfus` parle le même protocole (`python/board.py`).

Installer `tools/requirements.txt` avec le Python utilisé par la GUI. Pour consulter une carte, sans démarrer de tir :

```powershell
python firmware/stm32f401/tools/safety_client.py --port COM5
```

Le numéro de port est à remplacer. Le programme ne démarre un tir qu’avec une configuration, l’option explicite `--start` et un armement physique. Ne pas utiliser l’exemple synthétique sur un sujet. Le simulateur natif de protocole est un outil de test PC ; il ne simule pas les circuits analogiques ni le STM32.

## Compilation et tests

Depuis le dossier du projet, avec Python 3 :

```powershell
python hardware/tools/setup_firmware_toolchain.py
python firmware/stm32f401/build.py
python firmware/stm32f401/build.py --bench
python firmware/stm32f401/run_checks.py
```

Le compilateur portable Zig 0.14.1 est téléchargé depuis le site officiel et vérifié par SHA-256. Les en-têtes CMSIS et le démarrage ST sont figés par révision ; leurs licences et empreintes sont dans `vendor/`. L’application utilise les registres CMSIS, sans dépendance à un projet Cube généré ou à FreeRTOS. Aucun téléchargement n’est nécessaire après installation du compilateur et des sources.

Pour intégrer des mesures réelles, copier le JSON d’exemple et remplacer tous les coefficients. `--profile chemin.json` génère l’objet de calibration en lecture seule dans l’image. Un profil marqué qualifié exige tous les enregistrements de qualification ; ces déclarations ne remplacent pas les mesures et la revue. La fréquence du tir doit correspondre exactement au profil dans cette première version. Une table multifréquence pourra être ajoutée en logiciel, sans nouvelle broche.

`run_checks.py` enchaîne les trois compilations, les tests C natifs, les tests Python, l’intégration Python ↔ serveur C et les audits de ressources et d’interface matérielle ; le bilan est écrit dans `build/check_results.json`. Les trois compilations, les tests C natifs, les 12 tests Python de l’adaptateur, les 9 tests d’intégration et les deux audits passent sur PC ; rien de cela n’est exécuté sur la carte. Le contrôle d’application Windows peut bloquer par moments les exécutables de test (erreur 4551) : relancer, sans le désactiver.

## Limites

L’image occupe environ 24 ko de flash et 43 ko de RAM statique ; il reste environ 46 ko de RAM après une pile de 8 ko. Cela ne prouve pas les délais sur la carte : les calibrations, la thermique des alimentations, les séquences d’alimentation, la directivité du coupleur, les voies de coupure et les pannes analogiques relèvent d’essais sur banc (`ACCEPTANCE_BENCH.md`). Les canaux analogiques sont décrits dans [PROTOCOL.md](PROTOCOL.md#canaux-analogiques-effectivement-câblés).

Le firmware n’atteste pas une tolérance à toutes les pannes uniques, une absence de bugs ou une conformité médicale. Il ne détecte pas à lui seul un commutateur analogique bloqué, un câble de prélèvement débranché, ni une calibration erronée mais déclarée valide. La protection rapide reste matérielle ; la présence d’un heartbeat correct ne prouve pas qu’un logiciel arbitrairement erroné calcule juste.

## Entrée TR de l’IRM (PB6)

Le signal TR de l’IRM (TTL 0–5 V) arrive sur le BNC J24, traverse l’optocoupleur U102 (isolation galvanique) puis l’inverseur U103, et atteint PB6 (J15, broche 18) configurée en capture TIM4_CH1, front montant, filtre d’entrée de 3,2 µs. Chaque front accepté (intervalle ≥ 200 µs) est horodaté sur la même base de temps que GATE et envoyé au PC par un message 0x83 (voir PROTOCOL.md). Cette voie est purement informative : elle n’intervient jamais dans une décision de sécurité. L’optocoupleur ajoute au front un retard et une gigue de quelques microsecondes à quelques dizaines de microsecondes (non mesurés).

## Délai de stabilisation du contacteur de l'ampli

`START` (déblocage de la gate) est refusé tant que `PA_PWR_REQ` n'est pas actif depuis 2 s (`FW_PA_SETTLE_US`, dans `include/app.h`) : séquence conseillée par Tomco (secteur, puis alimentation interne, puis déblocage) et appel de courant à la mise sous tension (25 A à 115 V, 40 A à 230 V). Le refus est une réponse d'erreur, pas un défaut. Le bit 256 du statut (`I_PA_READY`, client Python : `pa_power_ready`) indique que le délai est écoulé. Sans sortie `PA_PWR_REQ` enregistrée, aucune attente.

## Protections logicielles et charge de calcul

La simulation du binaire est décrite dans `simulation/README_simulation.md`.

**Charge et démarrage**
- Les flottants utilisent l'unité matérielle (`-mcpu=cortex_m4+vfp4d16sp` dans `build.py`) ; émulés par logiciel, ils dépasseraient le budget de 0,5 ms du traitement ADC.
- Après la récupération d'un bloc DMA, l'horodatage est relu. Un dépassement de capture TIM4 retire les permissions, resynchronise le niveau GATE et déclare l'historique incertain.
- `fw_sample_block()` traite un bloc de 100 paires sans division par échantillon.
- L'ADC ne démarre qu'après `fw_init()` (`board_sampling_start()`).
- Les rapports TR ne sont émis que s'il reste 256 octets dans le tampon d'émission (1 Ko) : une rafale de TR ne prive plus le statut de sa place.
- La programmation du DAC se fait par étapes (`dac80504_job_step()`, une étape de moins de 30 µs par tour de boucle) au lieu d'un bloc de 550 µs. `fw_configure()` rend la main aussitôt, `fw_dac_service()` termine la programmation ; un échec ou un dépassement de 20 ms lève `F_DAC`.

**Bits de défaut de supervision interne (`safety_core.h`)**

| Bit | Défaut | Détecte |
|---|---|---|
| 19 | `F_STACK` | débordement de pile (16 mots sentinelles au-dessus de `_ebss`) |
| 20 | `F_INTEGRITY` | invariant d'état violé (`fw_check_invariants`), limites ou seuils altérés depuis la configuration (CRC scellé), calibration altérée en flash |
| 21 | `F_FLOW` | une étape obligatoire de la boucle n'a pas été exécutée pendant une période de 4 ms du watchdog |
| 22 | `F_RESET` | démarrage après un reset du watchdog, logiciel ou basse consommation : la carte démarre en défaut, CLEAR obligatoire |
| 23 | `F_RF_STUCK` | RF_PRESENT sans gate (entrée ni sortie) pendant 2 ms : l'ampli ignore la gate ; le défaut ouvre le contacteur secteur (PA_PWR_REQ) |

- Les invariants (par exemple « Out actif implique état FIRING ») sont vérifiés à chaque tour dans `fw_poll()`. Les contrôles de CRC se font toutes les 10 ms et juste avant chaque tir (`fw_start`).
- Le watchdog externe n'est servi que si le déroulement est complet (module `flow_monitor`), en plus des conditions précédentes.
- Le CRC32 utilise une table de 16 entrées (`crc32.c`) : quatre fois plus rapide, résultat identique (`123456789` donne `0xCBF43926`).

**Hors périmètre** : CRC de l'image flash complète (demande une étape de build qui l'écrit dans l'image), MPU, redondance des sorties.
