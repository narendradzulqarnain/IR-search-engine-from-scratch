import array

class StandardPostings:
    """ 
    Class dengan static methods, untuk mengubah representasi postings list
    yang awalnya adalah List of integer, berubah menjadi sequence of bytes.
    Kita menggunakan Library array di Python.

    ASUMSI: postings_list untuk sebuah term MUAT di memori!

    Silakan pelajari:
        https://docs.python.org/3/library/array.html
    """

    @staticmethod
    def encode(postings_list):
        """
        Encode postings_list menjadi stream of bytes

        Parameters
        ----------
        postings_list: List[int]
            List of docIDs (postings)

        Returns
        -------
        bytes
            bytearray yang merepresentasikan urutan integer di postings_list
        """
        # Untuk yang standard, gunakan L untuk unsigned long, karena docID
        # tidak akan negatif. Dan kita asumsikan docID yang paling besar
        # cukup ditampung di representasi 4 byte unsigned.
        return array.array('L', postings_list).tobytes()

    @staticmethod
    def decode(encoded_postings_list):
        """
        Decodes postings_list dari sebuah stream of bytes

        Parameters
        ----------
        encoded_postings_list: bytes
            bytearray merepresentasikan encoded postings list sebagai keluaran
            dari static method encode di atas.

        Returns
        -------
        List[int]
            list of docIDs yang merupakan hasil decoding dari encoded_postings_list
        """
        decoded_postings_list = array.array('L')
        decoded_postings_list.frombytes(encoded_postings_list)
        return decoded_postings_list.tolist()

    @staticmethod
    def encode_tf(tf_list):
        """
        Encode list of term frequencies menjadi stream of bytes

        Parameters
        ----------
        tf_list: List[int]
            List of term frequencies

        Returns
        -------
        bytes
            bytearray yang merepresentasikan nilai raw TF kemunculan term di setiap
            dokumen pada list of postings
        """
        return StandardPostings.encode(tf_list)

    @staticmethod
    def decode_tf(encoded_tf_list):
        """
        Decodes list of term frequencies dari sebuah stream of bytes

        Parameters
        ----------
        encoded_tf_list: bytes
            bytearray merepresentasikan encoded term frequencies list sebagai keluaran
            dari static method encode_tf di atas.

        Returns
        -------
        List[int]
            List of term frequencies yang merupakan hasil decoding dari encoded_tf_list
        """
        return StandardPostings.decode(encoded_tf_list)

class VBEPostings:
    """ 
    Berbeda dengan StandardPostings, dimana untuk suatu postings list,
    yang disimpan di disk adalah sequence of integers asli dari postings
    list tersebut apa adanya.

    Pada VBEPostings, kali ini, yang disimpan adalah gap-nya, kecuali
    posting yang pertama. Barulah setelah itu di-encode dengan Variable-Byte
    Enconding algorithm ke bytestream.

    Contoh:
    postings list [34, 67, 89, 454] akan diubah dulu menjadi gap-based,
    yaitu [34, 33, 22, 365]. Barulah setelah itu di-encode dengan algoritma
    compression Variable-Byte Encoding, dan kemudian diubah ke bytesream.

    ASUMSI: postings_list untuk sebuah term MUAT di memori!

    """

    @staticmethod
    def vb_encode_number(number):
        """
        Encodes a number using Variable-Byte Encoding
        Lihat buku teks kita!
        """
        bytes = []
        while True:
            bytes.insert(0, number % 128) # prepend ke depan
            if number < 128:
                break
            number = number // 128
        bytes[-1] += 128 # bit awal pada byte terakhir diganti 1
        return array.array('B', bytes).tobytes()

    @staticmethod
    def vb_encode(list_of_numbers):
        """ 
        Melakukan encoding (tentunya dengan compression) terhadap
        list of numbers, dengan Variable-Byte Encoding
        """
        bytes = []
        for number in list_of_numbers:
            bytes.append(VBEPostings.vb_encode_number(number))
        return b"".join(bytes)

    @staticmethod
    def encode(postings_list):
        """
        Encode postings_list menjadi stream of bytes (dengan Variable-Byte
        Encoding). JANGAN LUPA diubah dulu ke gap-based list, sebelum
        di-encode dan diubah ke bytearray.

        Parameters
        ----------
        postings_list: List[int]
            List of docIDs (postings)

        Returns
        -------
        bytes
            bytearray yang merepresentasikan urutan integer di postings_list
        """
        gap_postings_list = [postings_list[0]]
        for i in range(1, len(postings_list)):
            gap_postings_list.append(postings_list[i] - postings_list[i-1])
        return VBEPostings.vb_encode(gap_postings_list)

    @staticmethod
    def encode_tf(tf_list):
        """
        Encode list of term frequencies menjadi stream of bytes

        Parameters
        ----------
        tf_list: List[int]
            List of term frequencies

        Returns
        -------
        bytes
            bytearray yang merepresentasikan nilai raw TF kemunculan term di setiap
            dokumen pada list of postings
        """
        return VBEPostings.vb_encode(tf_list)

    @staticmethod
    def vb_decode(encoded_bytestream):
        """
        Decoding sebuah bytestream yang sebelumnya di-encode dengan
        variable-byte encoding.
        """
        n = 0
        numbers = []
        decoded_bytestream = array.array('B')
        decoded_bytestream.frombytes(encoded_bytestream)
        bytestream = decoded_bytestream.tolist()
        for byte in bytestream:
            if byte < 128:
                n = 128 * n + byte
            else:
                n = 128 * n + (byte - 128)
                numbers.append(n)
                n = 0
        return numbers

    @staticmethod
    def decode(encoded_postings_list):
        """
        Decodes postings_list dari sebuah stream of bytes. JANGAN LUPA
        bytestream yang di-decode dari encoded_postings_list masih berupa
        gap-based list.

        Parameters
        ----------
        encoded_postings_list: bytes
            bytearray merepresentasikan encoded postings list sebagai keluaran
            dari static method encode di atas.

        Returns
        -------
        List[int]
            list of docIDs yang merupakan hasil decoding dari encoded_postings_list
        """
        decoded_postings_list = VBEPostings.vb_decode(encoded_postings_list)
        total = decoded_postings_list[0]
        ori_postings_list = [total]
        for i in range(1, len(decoded_postings_list)):
            total += decoded_postings_list[i]
            ori_postings_list.append(total)
        return ori_postings_list

    @staticmethod
    def decode_tf(encoded_tf_list):
        """
        Decodes list of term frequencies dari sebuah stream of bytes

        Parameters
        ----------
        encoded_tf_list: bytes
            bytearray merepresentasikan encoded term frequencies list sebagai keluaran
            dari static method encode_tf di atas.

        Returns
        -------
        List[int]
            List of term frequencies yang merupakan hasil decoding dari encoded_tf_list
        """
        return VBEPostings.vb_decode(encoded_tf_list)

class EliasGammaPostings:
    """
    Elias Gamma encoding untuk postings list.
    Sama seperti VBEPostings, yang disimpan adalah gap-nya (kecuali
    posting pertama). Barulah di-encode dengan algoritma Elias Gamma
    dan dikemas ke dalam bytestream.

    Elias Gamma untuk bilangan positif n:
      - Hitung k = floor(log2(n))
      - Tulis k buah '0' (unary prefix)
      - Tulis representasi biner k+1 bit dari n

    Contoh: n=6 -> k=2 -> prefix '00' + biner '110' -> '00110'
    """

    @staticmethod
    def eg_encode_number(n):
        """
        Meng-encode satu bilangan bulat positif n menjadi bitstring
        Elias Gamma.

        Parameters
        ----------
        n : int
            Bilangan bulat positif yang akan di-encode (n >= 1)

        Returns
        -------
        str
            Bitstring Elias Gamma (karakter '0' dan '1')
        """
        if n < 1:
            raise ValueError("Elias Gamma hanya mendukung bilangan positif (n >= 1)")
        k = n.bit_length() - 1        # floor(log2(n))
        return '0' * k + format(n, f'0{k + 1}b')

    @staticmethod
    def eg_encode(list_of_numbers):
        """
        Meng-encode list of numbers menjadi bytestream menggunakan
        Elias Gamma Encoding. Semua kode bit digabungkan lalu dikemas
        ke bytes (zero-padded di kanan ke kelipatan 8 bit).

        Parameters
        ----------
        list_of_numbers : List[int]
            List bilangan positif yang akan di-encode

        Returns
        -------
        bytes
        """
        bitstring = ''.join(EliasGammaPostings.eg_encode_number(n)
                            for n in list_of_numbers)
        # Pad ke kelipatan 8 bit
        padding = (8 - len(bitstring) % 8) % 8
        bitstring += '0' * padding
        # Simpan jumlah padding di byte pertama agar decode akurat
        result = bytes([padding])
        result += bytes(int(bitstring[i:i+8], 2)
                        for i in range(0, len(bitstring), 8))
        return result

    @staticmethod
    def eg_decode(encoded_bytestream):
        """
        Mendekode bytestream hasil eg_encode menjadi list of integers.

        Parameters
        ----------
        encoded_bytestream : bytes

        Returns
        -------
        List[int]
        """
        padding = encoded_bytestream[0]
        data_bytes = encoded_bytestream[1:]
        bitstring = ''.join(format(b, '08b') for b in data_bytes)
        # Buang padding di akhir
        if padding > 0:
            bitstring = bitstring[:-padding]

        numbers = []
        i = 0
        while i < len(bitstring):
            # Hitung jumlah leading zeros (k)
            k = 0
            while i < len(bitstring) and bitstring[i] == '0':
                k += 1
                i += 1
            # Baca k+1 bit berikutnya
            if i + k < len(bitstring) + 1 and i + k <= len(bitstring):
                n = int(bitstring[i:i + k + 1], 2)
                numbers.append(n)
                i += k + 1
            else:
                break
        return numbers

    @staticmethod
    def encode(postings_list):
        """
        Encode postings_list to a bytestream using Elias Gamma Encoding.
        Converts to a gap-based list first. Adds 1 to every gap before
        encoding to ensure all values are >= 1 (required by Elias Gamma),
        which handles doc ID 0 and zero-valued gaps.

        Parameters
        ----------
        postings_list : List[int]

        Returns
        -------
        bytes
        """
        gap_list = [postings_list[0]]
        for i in range(1, len(postings_list)):
            gap_list.append(postings_list[i] - postings_list[i - 1])
        # Shift by +1 so all values are >= 1 (Elias Gamma requires n >= 1)
        return EliasGammaPostings.eg_encode([g + 1 for g in gap_list])

    @staticmethod
    def encode_tf(tf_list):
        """
        Encode list of term frequencies to a bytestream.
        Adds 1 to each TF before encoding to guard against any zero
        values and keep the encoding consistent with decode_tf.

        Parameters
        ----------
        tf_list : List[int]

        Returns
        -------
        bytes
        """
        return EliasGammaPostings.eg_encode([tf + 1 for tf in tf_list])

    @staticmethod
    def decode(encoded_postings_list):
        """
        Decode bytestream back to a postings list (reconstruct from gaps).
        Subtracts 1 from each decoded gap to reverse the +1 shift in encode.

        Parameters
        ----------
        encoded_postings_list : bytes

        Returns
        -------
        List[int]
        """
        # Subtract 1 to reverse the +1 shift applied during encode
        gap_list = [g - 1 for g in EliasGammaPostings.eg_decode(encoded_postings_list)]
        total = gap_list[0]
        result = [total]
        for i in range(1, len(gap_list)):
            total += gap_list[i]
            result.append(total)
        return result

    @staticmethod
    def decode_tf(encoded_tf_list):
        """
        Decode bytestream back to a list of term frequencies.
        Subtracts 1 to reverse the +1 shift applied during encode_tf.

        Parameters
        ----------
        encoded_tf_list : bytes

        Returns
        -------
        List[int]
        """
        return [tf - 1 for tf in EliasGammaPostings.eg_decode(encoded_tf_list)]


if __name__ == '__main__':
    
    postings_list = [34, 67, 89, 454, 2345738]
    tf_list = [12, 10, 3, 4, 1]
    for Postings in [StandardPostings, VBEPostings, EliasGammaPostings]:
        print(Postings.__name__)
        encoded_postings_list = Postings.encode(postings_list)
        encoded_tf_list = Postings.encode_tf(tf_list)
        print("byte hasil encode postings: ", encoded_postings_list)
        print("ukuran encoded postings   : ", len(encoded_postings_list), "bytes")
        print("byte hasil encode TF list : ", encoded_tf_list)
        print("ukuran encoded postings   : ", len(encoded_tf_list), "bytes")
        
        decoded_posting_list = Postings.decode(encoded_postings_list)
        decoded_tf_list = Postings.decode_tf(encoded_tf_list)
        print("hasil decoding (postings): ", decoded_posting_list)
        print("hasil decoding (TF list) : ", decoded_tf_list)
        assert decoded_posting_list == postings_list, "hasil decoding tidak sama dengan postings original"
        assert decoded_tf_list == tf_list, "hasil decoding tidak sama dengan postings original"
        print()
