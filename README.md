# Detecção de EPI na Jetson AGX Orin

O detector YOLO11n localiza capacete, luvas, colete, botas, óculos, pessoa e empilhadeira. Cinco classes adicionais descrevem regiões visíveis sem o EPI correspondente. Cada detecção tem uma caixa em pixels e uma confiança. Uma região fora do campo de visão da Logitech tem status desconhecido.

## Resultado na Orin

Após dez épocas, o checkpoint foi recarregado e avaliado nas 200 imagens de validação (2.961 caixas). A precisão média foi 78,6%, o recall médio 59,0%, o mAP50 65,5% e o mAP50–95 44,3%. A classe `no_goggle` teve recall de 1,2% e AP50 de 6,4% em 82 anotações. O detector perde a maioria das ocorrências de olhos visíveis sem proteção. As métricas por classe estão em [validation.json](reports/validation.json).

O programa de inferência processou na GPU um vídeo de três quadros construído a partir de imagens da validação (8, 8 e 19 detecções com confiança mínima de 0,25). A execução posterior com a Logitech física está descrita abaixo. A preparação preservou as 1.000 imagens e 14.863 caixas. Cinco caixas foram sinalizadas e inspecionadas. [Revisão dos outliers](reports/revisao.md)

## Executar na Orin

Na Orin usada no desenvolvimento, ative o ambiente com `source ~/v2_jetson_orin/.venv/bin/activate`. Em outra Jetson, prepare PyTorch e torchvision com CUDA para o JetPack instalado, depois instale as dependências no mesmo ambiente. Execute os comandos na raiz do repositório.

```bash
python -m pip install -r requirements.txt
python -c 'import torch; print(torch.__version__, torch.cuda.is_available())'
python detect.py --weights models/epi.pt --source caminho/para/imagem.jpg
```

A saída padrão contém uma linha JSON por quadro, inclusive para quadros sem detecções. As coordenadas seguem a ordem esquerda, topo, direita, base. Use `--show` com uma sessão gráfica para exibir as caixas. Em vídeo, pressione Q para encerrar. Use `--conf` para ajustar o limiar de exibição, inicialmente 0,25.

## Logitech BRIO ao vivo no Chefão

A Jetson Nano do Go1 executa o detector em C++ com ONNX Runtime na CPU. A Logitech BRIO fornece quadros de 640 × 480 via USB. O detector redimensiona para 320 × 320 com preenchimento, usa confiança mínima de 0,25 e transmite o JPEG com as detecções por SSH. A Orin abre a janela usando GStreamer. Na instalação testada, a câmera é `/dev/video1`. O script usa o caminho estável da BRIO.

Na Orin, para reabrir a transmissão com o programa já instalado na Nano:

```bash
bash nano/assistir.sh
```

Informe a senha SSH no terminal se solicitada. Feche a janela ou pressione Ctrl+C no terminal de lançamento para encerrar. O fluxo foi verificado com a câmera física a cerca de 4 quadros/s. As métricas do treino acima foram obtidas a 512 pixels. A qualidade da versão de 320 pixels em campo ainda precisa de avaliação.

### Reinstalar a versão embarcada

Copie `models/epi.onnx`, `nano/live.cpp` e `nano/build.sh` mantendo essa estrutura em `~/Chefao-nvidia` na Nano. Coloque o pacote oficial ONNX Runtime ARM64 1.12.1 na pasta `nano` e compile na própria placa com os cabeçalhos do OpenCV 4 disponíveis em `/usr/local/include/opencv4`.

```bash
cd ~/Chefao-nvidia/nano
wget -O ort.tgz https://github.com/microsoft/onnxruntime/releases/download/v1.12.1/onnxruntime-linux-aarch64-1.12.1.tgz
echo '638e2ec3122a8deac4808670be51e607c5aaacbb662d54ede77bffa0a239d300  ort.tgz' | sha256sum -c -
tar -xzf ort.tgz
sh build.sh
```

Para regenerar o modelo embarcado na Orin com o ambiente de treino:

```bash
yolo export model=models/epi.pt format=onnx imgsz=320 opset=12 simplify=True
```

## Reproduzir a preparação e o treino

```bash
mkdir -p data
wget -O data/construction-ppe.zip https://github.com/ultralytics/assets/releases/download/v0.0.0/construction-ppe.zip
echo 'e5817aa9c73f33e525d76ca6bc6af4e4eac9dcea9bcfef1cfd1a71c09fbc1232  data/construction-ppe.zip' | sha256sum -c -
unzip -q data/construction-ppe.zip -d data
python prepare.py data/construction-ppe data/clean
wget -O data/yolo11n.pt https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt
echo '0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1  data/yolo11n.pt' | sha256sum -c -
python train.py --data "$PWD/data/clean/data.yaml" --weights data/yolo11n.pt
python evaluate.py --data "$PWD/data/clean/data.yaml"
```

A preparação cria uma cópia e exige uma pasta de saída nova. Ela confere a decodificação da imagem, a classe, o tamanho da caixa e seus limites normalizados. Exclui amostras inválidas ou imagens de pixels idênticos, com prioridade para validação, e remove anotações idênticas dentro da imagem. Por classe, calcula no treino os quartis do logaritmo da área relativa e da razão largura/altura. Caixas além de três intervalos interquartis são mantidas e registradas para revisão com o nome da imagem e a linha da anotação preparada. O relatório está em `reports/audit.json`.

O treino parte dos pesos COCO de YOLO11n com entrada de 512 pixels e escolhe o checkpoint pela validação oficial. Os parâmetros ficam em `reports/args.yaml`, a série por época em `reports/training.csv` e o checkpoint em `models/epi.pt`.

## Créditos

Ultralytics Construction-PPE Dataset, equipe Ultralytics, novembro de 2026. Imagens e anotações têm licença CC BY 4.0. Este repositório fornece o procedimento de download e registra as alterações da preparação no relatório de auditoria. [Dataset](https://docs.ultralytics.com/pt/datasets/detect/construction-ppe/) · [Licença do dataset](reports/DATASET-LICENSE.txt) · [Ultralytics YOLO](https://github.com/ultralytics/ultralytics)
