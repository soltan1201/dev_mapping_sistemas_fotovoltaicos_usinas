# Comandos Linux — servidor de mosaicos

Comandos para monitorar e inspecionar os mosaicos Planet NICFI no servidor e para
reparar o acesso SMB depois da troca de IP (`192.168.25.252` → `192.168.1.252`).

Sistema: **Arch Linux** (cliente e servidor).

Pacotes usados (instale só o que faltar):

```bash
sudo pacman -S --needed gdal samba cifs-utils gvfs-smb smbclient seahorse
#  gdal       → gdalinfo
#  samba      → servidor SMB (smb.service / nmb.service)
#  smbclient  → smbclient (cliente)
#  cifs-utils → mount -t cifs / fstab
#  gvfs-smb   → smb:// no gerenciador de arquivos (Nautilus, Thunar, ...)
#  seahorse   → senhas salvas (GNOME keyring)
```

```bash
D=/srv/almacen/db_images/tif_planet_2025
```

---

## 1. Espaço ocupado

```bash
df -h /srv/almacen                                      # disco: tamanho, usado, livre
du -sh $D                                               # total da pasta
du -h --max-depth=1 /srv/almacen/db_images | sort -h    # cada pasta do db_images
watch -n 60 "du -sh $D; ls $D/*.tif | wc -l"            # acompanha a cada 60 s (durante download)
```

## 2. Listar e conhecer os arquivos

```bash
ls $D/*.tif | wc -l                                     # quantos TIFs
ls -lhS $D | head -20                                   # 20 maiores
ls -lhSr $D/*.tif | head -20                            # 20 menores (incompletos?)
find $D -name '*.tif' -size 0                           # vazios (0 bytes)
find $D -name '*.tif' -size -10M -exec ls -lh {} +      # suspeitos (< 10 MB)
ls -lt $D | head -20                                    # mais recentes
ls $D | grep -v -E '^[0-9a-f]{20}_[0-9]{4}\.tif$'       # nomes fora do padrão idGrade_ano.tif
ls $D/*.tif | sed -E 's/.*_([0-9]{4})(-.*)?\.tif/\1/' | sort | uniq -c   # quantidade por ano
```

Metadados e integridade (precisa do pacote `gdal`):

```bash
gdalinfo $D/00000000000000000b09_2025.tif | head -30    # bandas, CRS, dimensão

# TIFs corrompidos (lento: abre cada arquivo)
for f in $D/*.tif; do gdalinfo "$f" >/dev/null 2>&1 || echo "CORROMPIDO: $f"; done
```

Inventário em CSV para o `limpar_drive_predict_colab.ipynb`:

```bash
python src/posprocessing/listar_tifs_servidor.py        # ou abrir listar_tifs_servidor.ipynb no Jupyter
```

### Contar arquivos do predict

Defina a variável antes; sem ela `$P` fica vazio e o `ls` lista a pasta atual.

```bash
P=/srv/almacen/db_images/predict_fv_tif_2025

ls $P | wc -l                                           # total de arquivos
ls $P/*_pred.tif | wc -l                                # máscaras de predict (só imagens com FV)
find $P -type f | wc -l                                 # inclui subpastas
du -sh $P                                               # espaço ocupado
wc -l < $P/progresso.csv                                # imagens processadas (+1 do cabeçalho)
ls $D/*.tif | wc -l                                     # imagens de entrada, para comparar
```

> O número de `_pred.tif` é menor que o de TIFs de entrada mesmo com o predict completo:
> só é gravado quando a imagem tem FV. Use o `progresso.csv` para ver o avanço.
> `Input/output error` no `ls` → problema no disco, ver seção 5.

## 3. Arquivos sem uso há mais de 1 ano

```bash
find $D -type f -atime +365 -exec ls -lhu {} +          # sem acesso (leitura) há +365 dias
find $D -type f -mtime +365 -exec ls -lh {} +           # sem modificação há +365 dias

# quanto espaço ocupam
find $D -type f -atime +365 -printf '%s\n' | awk '{s+=$1} END {printf "%.1f GB\n", s/1e9}'

# no disco todo, arquivos > 100 MB sem acesso há +1 ano
find /srv/almacen -type f -atime +365 -size +100M -printf '%AY-%Am-%Ad %10s %p\n' | sort | head -50

# confere se o disco registra o acesso
mount | grep /srv/almacen
```

> `-atime` só é confiável se o disco estiver montado com `relatime` (padrão).
> Se aparecer `noatime` no `mount`, use apenas `-mtime`.

---

## 4. SMB — `smb://192.168.1.252`

O SSH para `192.168.1.252` funciona, então rede e IP estão certos. O problema está no
serviço Samba do servidor ou na configuração do cliente, que ainda aponta para o IP antigo.

### 4.1 No servidor (via ssh)

```bash
ssh <usuario>@192.168.1.252

systemctl status smb nmb            # serviços do Samba no Arch
sudo systemctl restart smb nmb
sudo systemctl enable smb nmb       # sobe junto no boot
journalctl -u smb -n 50 --no-pager  # últimos erros do Samba

ss -tlnp | grep -E ':445|:139'      # Samba escutando nas portas 445/139?
ls -l /etc/samba/smb.conf           # no Arch o pacote NÃO cria esse arquivo: sem ele o smb não sobe
testparm -s                         # valida /etc/samba/smb.conf e lista os compartilhamentos
grep -n -E 'interfaces|hosts allow|bind' /etc/samba/smb.conf   # restrição ao IP/rede antiga?
```

Se o `smb.conf` tiver `interfaces = 192.168.25.0/24` ou `hosts allow = 192.168.25.`, troque para a
rede nova e reinicie:

```bash
sudo sed -i.bak 's/192\.168\.25\./192.168.1./g' /etc/samba/smb.conf
testparm -s && sudo systemctl restart smb nmb
```

Firewall (o Arch não vem com firewall ativo; confira qual está em uso):

```bash
systemctl is-active ufw firewalld nftables iptables

# ufw
sudo ufw status
sudo ufw allow from 192.168.1.0/24 to any app CIFS

# firewalld
sudo firewall-cmd --permanent --add-service=samba && sudo firewall-cmd --reload

# nftables puro: procure regras que liberam só a rede antiga
sudo nft list ruleset | grep -n -E '192\.168\.25|445|139'
grep -n '192.168.25' /etc/nftables.conf
```

### 4.2 No cliente (sua máquina)

Testa o acesso:

```bash
smbclient -L //192.168.1.252 -U <usuario>     # lista os compartilhamentos (pacote smbclient)
```

Encontra onde o IP antigo ficou gravado:

```bash
grep -rn "192.168.25.252" /etc/fstab ~/.config ~/.local/share/gvfs-metadata ~/.smbcredentials 2>/dev/null
cat ~/.config/gtk-3.0/bookmarks               # atalhos do gerenciador de arquivos
```

Troca o IP (o `.bak` guarda o original):

```bash
sudo sed -i.bak 's/192\.168\.25\.252/192.168.1.252/g' /etc/fstab
sed -i.bak 's/192\.168\.25\.252/192.168.1.252/g' ~/.config/gtk-3.0/bookmarks
```

Remonta — se está no `/etc/fstab` (cifs, precisa de `cifs-utils`):

```bash
sudo umount -l /mnt/<ponto>                   # solta a montagem antiga travada
sudo systemctl daemon-reload
sudo mount -a
```

Remonta — se abre pelo gerenciador de arquivos (gvfs):

```bash
gio mount -l                                  # montagens atuais
gio mount -u smb://192.168.25.252/<share>     # desmonta a antiga
gio mount smb://192.168.1.252/<share>         # monta a nova
```

Senha salva presa ao IP antigo: abra o `seahorse` (Senhas e chaves), apague a entrada de
`192.168.25.252` e monte de novo para digitar a senha.

Sem `gvfs-smb` instalado, o `smb://` não abre no gerenciador de arquivos. Depois de instalar,
encerre a sessão (ou `killall nautilus thunar`) para o gvfs recarregar.

### 4.3 Caso resolvido (2026-12-22): ufw preso à rede antiga

Causa: as regras do ufw no servidor liberavam 445/139/8888 só para `192.168.25.0/24`.

```bash
# servidor
sudo ufw allow from 192.168.1.0/24 to any port 445 proto tcp comment 'Samba'
sudo ufw allow from 192.168.1.0/24 to any port 139 proto tcp comment 'Samba NetBIOS'
sudo ufw allow from 192.168.1.0/24 to any port 8888 proto tcp comment 'Jupyter'
sudo ufw status numbered          # apagar as regras antigas de 192.168.25.0/24, do maior nº para o menor
```

Compartilhamentos do servidor: `almacen`, `Dados`.

Avisos do `smbclient` no cliente que podem ser ignorados:
- `Can't load /etc/samba/smb.conf` → o cliente não tem smb.conf; resolva com
  `sudo mkdir -p /etc/samba && echo -e '[global]\n   workgroup = WORKGROUP' | sudo tee /etc/samba/smb.conf`
- `SMB1 disabled -- no workgroup available` → normal (SMB1 desativado por segurança).

Montar no cliente:

```bash
gio mount smb://192.168.1.252/almacen              # gerenciador de arquivos (gvfs)

# ou fixo via fstab (cifs-utils)
sudo mkdir -p /mnt/almacen
printf 'username=superusuario\npassword=<senha>\n' > ~/.smbcredentials && chmod 600 ~/.smbcredentials
echo "//192.168.1.252/almacen /mnt/almacen cifs credentials=/home/superuser/.smbcredentials,uid=$(id -u),gid=$(id -g),iocharset=utf8,_netdev,nofail,x-systemd.automount 0 0" | sudo tee -a /etc/fstab
sudo systemctl daemon-reload && sudo mount /mnt/almacen
```

### 4.4 Evitar o problema na próxima troca de IP

Reserve o IP do servidor no DHCP do roteador, ou use um nome fixo:

```bash
echo "192.168.1.252  almacen" | sudo tee -a /etc/hosts
```

Depois use `smb://almacen/<share>`, `//almacen/<share>` no fstab e `ssh <usuario>@almacen`.
Na próxima mudança de IP, altere só essa linha.

---

## 5. Disco `/srv/almacen` com `Input/output error`

Caso de 2026-12-22: `ls` em `predict_fv_tif_2025` deu `Input/output error` e o
`smartctl` respondeu `INQUIRY failed` → o disco `sda` (7,3 TB, `sda1` em `/srv/almacen`)
parou de responder e saiu do barramento. O `lsblk` ainda mostra o disco porque o kernel
guarda a lista antiga.

Causas comuns em HD externo USB: fonte do case sem energia, cabo, ponte USB (placa do case),
suspensão que não volta. Também pode ser o disco físico falhando.

> **Atenção:** enquanto o erro não for entendido, não grave nada no disco (pare predict,
> downloads, cópias) e não rode `fsck` com o disco montado.

### 5.1 Identificar o disco

`/dev/sdX` nos exemplos é marcador: troque pelo disco real.

```bash
lsblk                                                   # discos e pontos de montagem
findmnt -no SOURCE /srv/almacen                         # partição, ex.: /dev/sda1
lsblk -no PKNAME $(findmnt -no SOURCE /srv/almacen)     # disco "pai", ex.: sda
lsblk -o NAME,TRAN,MODEL,SERIAL,SIZE /dev/sda           # TRAN = usb ou sata
lsblk -f                                                # tipo de sistema de arquivos
```

### 5.2 O que o kernel registrou

```bash
sudo dmesg -T | grep -iE 'sda|usb|reset|offline|i/o error' | tail -40
sudo dmesg -T | grep -iE 'i/o error|ata|sd[a-z]|ext4|xfs|btrfs|nvme' | tail -30
```

### 5.3 Saúde do disco (SMART)

```bash
sudo pacman -S --needed smartmontools

sudo smartctl -H /dev/sda                               # PASSED ou FAILED
sudo smartctl -d sat -H /dev/sda                        # disco atrás de ponte USB
sudo smartctl -A /dev/sda | grep -iE 'Reallocated|Pending|Uncorrect|CRC'
```

`INQUIRY failed` = o disco não respondeu nem ao comando de identificação → religar (5.4).

### 5.4 Religar o disco com segurança

```bash
# 1. parar quem usa o disco
sudo systemctl stop smb
sudo fuser -vm /srv/almacen                             # lista processos usando o disco

# 2. desmontar (-l solta a montagem travada)
sudo umount -l /srv/almacen
```

3. Desligue o HD da energia e do USB, espere 30 s e ligue de novo. Se puder, use outra porta
   USB (de preferência traseira) e confira a fonte do case.

```bash
# 4. o disco voltou? (pode voltar com outro nome, ex.: sdb)
sudo dmesg -T | tail -20
lsblk -o NAME,TRAN,MODEL,SIZE,MOUNTPOINTS

# 5. montar SOMENTE LEITURA primeiro
sudo mount -o ro /dev/sda1 /srv/almacen
ls /srv/almacen/db_images/predict_fv_tif_2025 | wc -l

# 6. SMART de novo, agora com o disco respondendo
sudo smartctl -H /dev/sda                               # USB: sudo smartctl -d sat -H /dev/sda
sudo smartctl -A /dev/sda | grep -iE 'Reallocated|Pending|Uncorrect|CRC'
```

### 5.5 Como ler o resultado

| Resultado | Diagnóstico | O que fazer |
|---|---|---|
| `PASSED` e `Reallocated` / `Pending` / `Uncorrect` = 0 | energia, cabo ou ponte USB | `fsck` com o disco **desmontado** antes de voltar a gravar |
| `FAILED` ou `Pending` / `Reallocated` > 0 | disco morrendo | copiar já para outro disco o que é insubstituível, começando por `predict_fv_tif_2025` (os mosaicos `tif_planet_2025` podem ser baixados de novo do GEE) |
| não volta nem depois de religar | ponte USB ou disco | testar em outra máquina ou tirar do case e ligar direto no SATA; **não** rodar `fsck` |

`fsck` (disco desmontado, conforme o tipo mostrado em `lsblk -f`):

```bash
sudo umount /srv/almacen
sudo fsck.ext4 -f /dev/sda1                             # ext4
sudo xfs_repair /dev/sda1                               # xfs
sudo btrfs check /dev/sda1                              # btrfs (só leitura; não use --repair sem backup)
sudo mount /srv/almacen                                 # remonta leitura/escrita (fstab)
sudo systemctl start smb
```
