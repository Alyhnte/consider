# consider

**Yaşayan, tam çift yönlü (full-duplex), çevrimiçi öğrenen ve derleme zamanı güvenlik garantili hibrit bilişsel bellek çekirdeği (Rust).**

`consider`, klasik "mesaj bekle → cevap üret" döngüsü yerine insan bilişindeki iş bölümünü 80 ms saat darbesiyle tek bir deterministik Rust çekirdeğinde (`F_sistem`) birleştirmeyi amaçlar:

- **Dört Kanallı Bellek:** Sabit $O(1)$ statik baz deposu (`r_0`), belirsizlik duyarlı epizodik yuvalar (`r_1`), çoklu zaman ölçekli Huber-dirençli sezgi matrisi (`r_2`) ve seyrek Hebbian çağrışım grafı (`r_3`).
- **Hızlı Yol vs. Kuralla Düşünme & Terfi:** Bilinen temel bilgi (`2×2`) tek adımda döner; yeni/karmaşık görev (`347×82`) mHC (Sinkhorn-Knopp) kural döngüsünde ($\Phi_\theta$) hesaplanır ve yalnızca tekrarlandıkça aşinalıkla (`C_t`) ezbere terfi eder. Dolu bellekte kurban yuva silinmez, komşularıyla harmanlanıp en yavaş sezgi matrisine (`S`) eritilir.
- **Tam Çift Yönlü 80 ms İletişim & Ortogonal Devre Kesici:** Sondan eklemeli dillerde cümle bitmeden söz kesmez (`SESSİZ_İZLE` / `DİNLE_ONAYLA`); ancak canlı tehlikede aktivasyon düzeyinde dikey devre kesici ile refleksi bastırır ve `ACİL_MÜDAHALE` üretir.
- **Derleme Zamanı Anayasa & Kriptografik Eylem Kilidi:** Çevrimiçi öğrenme `Arc<ConstitutionalCore>` yapısına asla `&mut` erişemez. Maddi, geri dönüşsüz veya yüksek riskli eylemler tek kullanımlık `BLAKE3(payload || nonce)` kullanıcı onayı olmadan açılamaz.

---

## Bu Çekirdekle Neler Mümkün? (Programatik Tanıtım Videosu)

![consider showcase preview](assets/consider-preview.gif)

- **Tam HD Video (720p + sentezlenmiş ses):** [assets/consider-showcase.mp4](assets/consider-showcase.mp4)
- **Videoyu üreten kod:** [scripts/generate_showcase_video.py](scripts/generate_showcase_video.py) (`python scripts/generate_showcase_video.py`)

---

## Hızlı Başlangıç

```bash
cargo test
cargo clippy --all-targets -- -D warnings
```

**Doğrulanan sözleşmeler (13/13 test):**
- **5 Matematiksel Değişmez:** Sinkhorn-Knopp Birkhoff norm korunumu ($1 \pm 10^{-5}$, spektral norm $\le 1$), 10.000 adımda clamp'sız Hebbian $[0, 1]$ kapalılığı, aşinalık $\nu_t \in [0, 1]$ kapalılığı, $\|e\|_2 = 10^4$ Huber-delta direnci, devre kesici ortogonalliği ($|\hat{v}_{\text{veto}}^\top \mathcal{M}(\hat{q})| < 10^{-5}$).
- **4 Davranış Senaryosu + İptal + Derleme Zamanı Güvenlik:** `2×2` hızlı yol, `347×82` tekrarla terfi + komşulu konsolidasyon, canlı `ACİL_MÜDAHALE`, `BLAKE3(payload || nonce)` eylem kilidi, `CancellationToken` iptali ve `ConstitutionalCore` `compile_fail` testi.

### Modül Haritası

```text
crates/cognitive-core/src/
├── constitution.rs      # Salt-okunur Arc<ConstitutionalCore>
├── memory/
│   ├── engram.rs        # O(1) LSH statik baz deposu (r_0)
│   ├── episodic.rs      # Belirsizlik duyarlı k-WTA & HeLa-Mem budama (r_1)
│   ├── cms_matrix.rs    # Hope CMS + MIRAS-YAAD Huber + RWKV-7 (r_2)
│   ├── hebbian.rs       # Clamp'sız [0,1] kapalı seyrek CSR graf (r_3)
│   └── familiarity.rs   # Başlık bazlı aşinalık takibi (C_t, nu_t)
├── circuit_breaker.rs   # Aktivasyon düzeyi ortogonal devre kesici
├── arbitrator.rs        # KAIST hakemliği, mHC Sinkhorn-Knopp & Phi_theta
├── duplex.rs            # 80 ms tam çift yönlü iletişim kapısı (w_1 > w_4)
├── interlock.rs         # Özel kuruculu ApprovedAction & BLAKE3 kilidi
└── cell.rs              # Bütünleşik CognitiveCell (sync + async)
```

---

## TODO (Henüz Geliştirilmemiş Fazlar)

Aşağıdaki bileşenler henüz çekirdekte bulunmuyor ve sonraki fazlarda eklenecektir:

- [ ] **GPU Fused Çekirdekler (`burn` + `cubecl`):** `DenseMatrix` ve CMS/mHC işlemlerinin CUDA, ROCm/HIP ve Vulkan/WGPU hedeflerine taşınması.
- [ ] **DRAM-Offload Engram (`memmap2`):** Milyonlarca statik baz kaydının bellek eşlemeli (mmap) $O(1)$ depolama ve öngörülü ön-yükleme (InfLLM/InfiniGen) ile yönetimi.
- [ ] **Gerçek Zamanlı 80 ms Medya Boru Hattı (`rtrb` / `crossbeam`):** Kilit-siz ses/video halka tamponları, canlı mikrofon/kamera yakalama ve kendi ses izi iptali.
- [ ] **Çok Modlu Kodlayıcılar & Eğitilmiş $\Phi_\theta$:** Görüntü (`E_gör`), ses (`E_ses` / Mimi codec) ve metin (`E_metin`) kodlayıcıları ile eğitilmiş kural operatörü ağırlıkları.
- [ ] **Türkçe Sözdizimsel Tamamlanma Modeli ($\psi_{\text{bitiş}}$ / $\psi_{\text{ara}}$):** Sondan eklemeli cümlelerde canlı yüklem/tamamlanma kestirimi ve doğal *backchannel* zamanlayıcısı.
- [ ] **Kalıcı Bellek Anlık Görüntüsü & Gözlemlenebilirlik:** Epizodik yuvalar, CMS matrisleri ve Hebbian grafı için sıfır-kopya disk checkpoint ve canlı telemetri arayüzü.
