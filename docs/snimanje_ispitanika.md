# Snimanje ispitanika: koraci i naredbe

Kratka radna lista za dan snimanja. Detaljni vodič je u `docs/recording_protocol.md`.

Naredbe se pokreću u **PowerShellu** iz mape projekta:

```powershell
cd C:\goreski\projects\EyeTracking
```

Šifra je uvijek `S` i dvije znamenke (S01, S02, …). Ime sudionika nikada ne ide
u naredbu, naziv datoteke ni u bilješke.

---

## Jednom na dan snimanja

1. Prijenosno računalo spojite na struju. Zatvorite ostale programe (Teams,
   preglednik, OneDrive).
2. Kameru i NIR rasvjetu postavite na označena mjesta i **uključite rasvjetu**.
3. Ako je **pylon Viewer** otvoren, zatvorite ga, jer kameru može koristiti samo
   jedan program.
4. Ako se kamera pomaknula ili je postav nov, ponovno namjestite sliku. Sjednite
   na vozačko mjesto i pokrenite:
   ```powershell
   .venv\Scripts\python.exe src\data_collection\camera_setup.py
   ```
   - Prstenom objektiva namjestite najveći „eye sharpness”.
   - Tipkama **W/S** (ekspozicija) i **E/D** (pojačanje) dovedite tekst do zelene
     boje.
   - Pritisnite **Q**.
   - Alat kreće od vrijednosti koje su već u `.env`.
   - **Q** sprema ekspoziciju i pojačanje u `.env` i izlazi.
   - **Esc** izlazi bez spremanja.
5. **Prvi dan u autu** napravite probu na sebi:
   ```powershell
   .\scripts\snimi.ps1 S00 -Proba
   ```
   Tijekom probe:
   - u bloku sa sunčanim naočalama provjerite da se **oko ne vidi kroz leću**;
   - nakon probe pokrenite `.\scripts\obradi.ps1 S00` i pogledajte pregledni
     list uzoraka.
6. Sunčane naočale trebaju biti **dezinficirane**.

---

## Za svakog sudionika (oko 35–45 min)

### A. Prije snimanja

7. **Uvjeti:** punoljetna osoba bez bolesti ili nedavne operacije oka i bez
   preosjetljivosti na svjetlo.
8. Sudionik čita **Obavijest** (Prilog 1) i postavlja pitanja.
9. Sudionik **potpisuje pristanak u dva primjerka** (Prilog 2). Zaokružite
   DA/NE za objavu slika očiju.
10. Dodijelite **sljedeću slobodnu šifru** i upišite je u popis šifra – ime. Popis
    se čuva odvojeno od snimki.
11. **Sjedalo** namjestite kao za vožnju.
    - Ako sudionik vozi s dioptrijskim naočalama, nosi ih, a u naredbi se dodaje
      `-Naocale clear`.
    - **Mobitel** je u krilu.
12. Naglas **ponovite upute**:
    > „Čut ćete kratke upute. Visoki ton znači *učinite sada*, a niski *vratite
    > pogled na cestu*. Kad Vas zamolim da pogledate retrovizor, brzinomjer,
    > zaslon ili mobitel, okrenite glavu kao inače u vožnji. Kad Vas zamolim da
    > zatvorite oči, držite ih zatvorenima do niskog tona. Kad prekrivate jedno
    > oko rukom ili mobitelom, držite oba oka otvorena, osim ako Vam se kaže da ih
    > zatvorite. Na pola snimanja dat ću Vam sunčane naočale. Snimanje traje oko
    > 11 minuta i tijekom njega neću govoriti.”

### B. Snimanje (oko 12 min)

13. Pokrenite snimanje:
    ```powershell
    .\scripts\snimi.ps1 S01 -Sesija 1                  # bez naočala
    .\scripts\snimi.ps1 S02 -Sesija 1 -Naocale clear   # s dioptrijskim naočalama
    ```
    **Sesiju uvijek upišite.** Šifra označava vozača, a sesija postav. Isti
    vozač snimljen s drugog položaja kamere ili rasvjete zadržava svoju šifru i
    dobiva sljedeću sesiju. Novi položaj upišite u `-Postav`:
    ```powershell
    .\scripts\snimi.ps1 S01 -Sesija 2 -Postav "parkirani auto, Fakultet informatike, ploca s instrumentima, 70 cm"
    ```
    | Sesija | Postav |
    |---|---|
    | 1 | stup upravljača (glavni postav, svi sudionici) |
    | 2 | drugi položaj kamere ili rasvjete |
    | 1b, 2b | ponovljeno snimanje istog postava nakon prekida |

    Nakon premještanja kamere ponovno pokrenite `camera_setup.py` (korak 4).
    Rasvjeta mora ostati najmanje 60 cm od lica.
    Skripta odbija snimati ako:
    - šifra nije oblika S01;
    - snimka s tom šifrom već postoji;
    - na disku je manje od 15 GB;
    - kamera nije postavljena.
14. Na pregledu (dolje desno) provjerite da su **oba oka vidljiva i oštra**. Ako
    nisu, pomaknite sjedalo, a ne kameru. Zatim pritisnite **razmaknicu**.
15. Tijekom snimanja **šutite** i pratite pregled. Ako sudionik kihne, nasmije
    se ili pogriješi, **ne prekidajte**. Zapišite vrijeme i što se dogodilo.
16. **Stanka 1:** dajte sunčane naočale i pritisnite **razmaknicu** kad ih
    sudionik stavi.
    **Stanka 2:** uzmite naočale natrag i pritisnite **razmaknicu**.
17. **Prekid** radite samo ako je nešto ozbiljno, npr. kamera se pomakne ili
    sudionik traži prekid.
    - Pritisnite **Q dvaput**. Snimljeno do tada se čuva.
    - Kasnije snimite ponovno s istim brojem i slovom:
      `.\scripts\snimi.ps1 S01 -Sesija 1b`. Broj uvijek označava postav, a
      slovo ponovljeno snimanje.
18. Na kraju skripta ispisuje `[SUCCESS] … frames in … min`. Trajanje treba biti
    oko **11 min**.
19. Zahvalite sudioniku i pitajte je li neka uputa bila nejasna. Zatim
    **dezinficirajte sunčane naočale**.

### C. Nakon snimanja (kad nitko ne snima)

20. Obradite snimku. To traje 15–25 min i opterećuje procesor, pa ne obrađujte
    dok netko snima. Najbolje je u pauzi ili na kraju dana.
    ```powershell
    .\scripts\obradi.ps1 S01 -Sesija 1
    ```
    Skripta izdvaja lice i oči, pokreće provjeru kvalitete (PASS/WARN/FAIL) i
    otvara pregledni list uzoraka.
21. Na **preglednom listu** svaki redak mora pokazivati ono što piše:
    - `open_visible`: otvorene oči;
    - `closed`: zatvorene oči;
    - `occluded`: ruka ili mobitel preko oka;
    - `sunglasses`: tamna leća kroz koju se oko ne vidi.
22. **Kopirajte** mapu `data\sessions\S01` na šifrirani disk (BitLocker).
23. Ukupno stanje svih snimki u bilo kojem trenutku:
    ```powershell
    .\scripts\obradi.ps1 -Sve
    ```

---

## Što učiniti kad provjera javi problem

| Provjera | Što znači | Što učiniti |
|---|---|---|
| recording | snimanje prekinuto ili proba | ako nedostaje puno, snimite ponovno s `-Sesija 1b` (2b za drugi postav) |
| frame rate | manje od 25 fps ili ispuštene slike | računalo na struju, zatvoriti programe, ne obrađivati za vrijeme snimanja |
| face | lice pronađeno u manje od 95 % slika | kut ili udaljenost kamere; snimite ponovno |
| eye mapping | lijevo i desno oko se zamjenjuju | rijetko; javite |
| closures | oči nisu vidljivo zatvorene | pogledajte pregledni list; ako je sudionik krivo razumio, snimite ponovno |
| glances | glava se gotovo ne pomiče za neke zone | samo informacija, neki gledaju samo očima; zapišite |
| blinks | više od 15 % slika izgleda kao treptaj | žmirkanje ili strm kut kamere; pogledajte pregledni list |
| labels | premalo slika očiju | obično posljedica prekida ili izgubljenog lica |

## Brojke

- Snimka zauzima oko 10 GB, a 15 sudionika oko 150 GB. Trenutno je slobodno oko
  400 GB.
- Kamera snima 1920×1200 pri oko 37 fps, s fiksnom ekspozicijom 14,2 ms i
  pojačanjem 0 dB.
