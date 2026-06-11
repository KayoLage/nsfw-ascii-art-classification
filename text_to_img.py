from PIL import Image, ImageDraw, ImageFont

def texto_para_imagem(
    texto,
    largura_saida,
    altura_saida,
    caminho_saida="saida.png",
    fonte_path="unifont-16.0.04.ttf",
    tamanho_fonte=20,
    cor_fundo=0,
    cor_texto=255,
    padding=4
):

    linhas = texto.strip("\n").split("\n")

    fonte = ImageFont.truetype(
        fonte_path,
        tamanho_fonte,
        encoding="unic"
    )

    imagem_temp = Image.new("L", (1, 1))
    draw_temp = ImageDraw.Draw(imagem_temp)

    bbox = draw_temp.textbbox(
        (0, 0),
        "⣿",
        font=fonte
    )

    largura_char = bbox[2] - bbox[0]
    altura_char = bbox[3] - bbox[1]

    ascent, descent = fonte.getmetrics()

    altura_real = ascent + descent

    largura_max_chars = max(len(linha) for linha in linhas)

    largura_img = largura_max_chars * largura_char + padding * 2
    altura_img = len(linhas) * altura_real + padding * 2

    imagem = Image.new(
        "L",
        (largura_img, altura_img),
        color=cor_fundo
    )

    draw = ImageDraw.Draw(imagem)

    for y, linha in enumerate(linhas):

        draw.text(
            (
                padding,
                padding + y * altura_real
            ),
            linha,
            font=fonte,
            fill=cor_texto
        )

    imagem = imagem.resize(
        (largura_saida, altura_saida),
        Image.NEAREST
    )

    imagem.save(caminho_saida)

    return imagem

if __name__ == "__main__":
    
    # LE dataset...

    # executa


    # salva as imagens

    print('Conversão concluída!')